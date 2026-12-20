use std::{
    cell::Cell,
    collections::HashSet,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use uuid::Uuid;

use crate::{
    Error, Result,
    database_connection::{Connection, ConnectionAccess},
};

const BACKUP_INTERVAL: Duration = Duration::from_secs(15 * 60);
const QUARANTINE_RETENTION: Duration = Duration::from_secs(30 * 24 * 60 * 60);
const SNAPSHOT_COPY_BUFFER_BYTES: usize = 8 * 1024 * 1024;
const RECENT_BACKUPS: usize = 8;
const DAILY_BACKUPS: usize = 7;

pub(crate) struct Maintenance {
    root: PathBuf,
    last_backup: Cell<Instant>,
    backed_up_changes: Cell<u64>,
}

impl Maintenance {
    pub(crate) fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            last_backup: Cell::new(Instant::now()),
            backed_up_changes: Cell::new(0),
        }
    }

    pub(crate) fn snapshot(&self, connection: &Connection) -> Result<()> {
        let directory = owned_directory(&self.root, ".backups")?;
        let timestamp = unix_time()?.as_nanos();
        let identity = Uuid::new_v4();
        let pending = PendingBackup(directory.join(format!(".pending-{identity}")));
        fs::create_dir(&pending.0)?;
        let staged = pending.0.join("snapshot.sqlite3");
        let source = connection.path().ok_or_else(|| {
            Error::InvalidDatabase("database connection has no file path".to_owned())
        })?;
        // Recover a hot rollback journal before copying the main database file.
        let _ =
            connection.pragma_query_value(None, "schema_version", |row| row.get::<_, i64>(0))?;
        // Keep writers and checkpoints out while copying the database and its WAL.
        connection.execute_batch("BEGIN IMMEDIATE")?;
        let copied = (|| {
            let journal_mode: String =
                connection.pragma_query_value(None, "journal_mode", |row| row.get(0))?;
            copy_database_files(source, &staged, journal_mode.eq_ignore_ascii_case("wal"))
        })();
        let rolled_back = connection.execute_batch("ROLLBACK");
        copied?;
        rolled_back?;

        {
            let backup = Connection::open(&staged)?;
            let mode: String =
                backup.pragma_update_and_check(None, "journal_mode", "DELETE", |row| row.get(0))?;
            if !mode.eq_ignore_ascii_case("delete") {
                return Err(Error::InvalidDatabase(format!(
                    "backup is not standalone: journal mode is `{mode}`"
                )));
            }
        }
        for suffix in ["-wal", "-shm"] {
            let sidecar = sidecar_path(&staged, suffix);
            if sidecar.try_exists()? {
                fs::remove_file(sidecar)?;
            }
        }
        File::options()
            .read(true)
            .write(true)
            .open(&staged)?
            .sync_all()?;
        let destination = directory.join(format!("snapshot-{timestamp}-{identity}.sqlite3"));
        fs::rename(staged, &destination)?;
        sync_directory(&directory)?;
        self.last_backup.set(Instant::now());
        self.backed_up_changes.set(connection.total_changes());
        prune_backups(&directory)?;
        self.prune_quarantine()?;
        Ok(())
    }

    pub(crate) fn snapshot_if_changed(&self, connection: &Connection) -> Result<()> {
        connection.ensure_healthy()?;
        if connection.total_changes() != self.backed_up_changes.get() {
            self.snapshot(connection)?;
        }
        Ok(())
    }

    pub(crate) fn run(&self, connection: &Connection) -> Result<()> {
        connection.ensure_healthy()?;
        if self.last_backup.get().elapsed() >= BACKUP_INTERVAL {
            self.snapshot_if_changed(connection)?;
        }
        Ok(())
    }

    pub(crate) fn quarantine(&self, paths: &[PathBuf]) -> Result<()> {
        if paths.is_empty() {
            return Ok(());
        }
        let directory = owned_directory(&self.root, ".quarantine")?;
        let batch = directory.join(format!("{}-{}", unix_seconds()?, Uuid::new_v4()));
        fs::create_dir(&batch)?;
        // Retain the managed relative path so recovery does not need database ownership.
        let mut directories = HashSet::new();
        for source in paths {
            let relative = source
                .strip_prefix(&self.root)
                .map_err(|_| Error::UnsafeMediaPath(source.clone()))?;
            let destination = batch.join(relative);
            if let Some(parent) = destination.parent() {
                fs::create_dir_all(parent)?;
                directories.extend(
                    parent
                        .ancestors()
                        .take_while(|path| path.starts_with(&batch))
                        .map(Path::to_path_buf),
                );
            }
            fs::rename(source, &destination)?;
            if let Some(parent) = source.parent() {
                directories.insert(parent.to_path_buf());
            }
        }
        for directory in directories {
            sync_directory(&directory)?;
        }
        sync_directory(&directory)?;
        Ok(())
    }

    pub(crate) fn prune_quarantine(&self) -> Result<()> {
        let directory = self.root.join(".quarantine");
        if !directory.exists() {
            return Ok(());
        }
        let directory = owned_directory(&self.root, ".quarantine")?;
        let now = unix_seconds()?;
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let name = entry.file_name();
            let Some(timestamp) = name.to_str().and_then(batch_timestamp::<u64>) else {
                continue;
            };
            if now.saturating_sub(timestamp) >= QUARANTINE_RETENTION.as_secs() {
                fs::remove_dir_all(entry.path())?;
            }
        }
        Ok(())
    }
}

fn owned_directory(root: &Path, name: &str) -> Result<PathBuf> {
    let path = root.join(name);
    match fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.file_type().is_dir() => Ok(path),
        Ok(_) => Err(Error::UnsafeMediaPath(path)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir(&path)?;
            Ok(path)
        }
        Err(error) => Err(error.into()),
    }
}

fn unix_time() -> Result<Duration> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| Error::Io(std::io::Error::other(error)))
}

fn unix_seconds() -> Result<u64> {
    Ok(unix_time()?.as_secs())
}

fn sync_directory(path: &Path) -> Result<()> {
    #[cfg(unix)]
    // SMB rejects fsync on directory handles with ENOTSUP.
    if let Err(error) = File::open(path)?.sync_all()
        && !error.raw_os_error().is_some_and(|code| {
            code == libc::ENOTSUP || code == libc::EOPNOTSUPP || code == libc::EINVAL
        })
    {
        return Err(error.into());
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

fn copy_database_files(source: &Path, destination: &Path, include_wal: bool) -> Result<()> {
    copy_file_large(source, destination)?;
    if include_wal {
        let source_wal = sidecar_path(source, "-wal");
        if source_wal.try_exists()? {
            copy_file_large(&source_wal, &sidecar_path(destination, "-wal"))?;
        }
    }
    Ok(())
}

fn copy_file_large(source: &Path, destination: &Path) -> Result<()> {
    let mut reader = File::open(source)?;
    let mut writer = File::create(destination)?;
    let mut buffer = vec![0; SNAPSHOT_COPY_BUFFER_BYTES];
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        writer.write_all(&buffer[..read])?;
    }
    Ok(())
}

fn sidecar_path(path: &Path, suffix: &str) -> PathBuf {
    let mut sidecar = path.as_os_str().to_os_string();
    sidecar.push(suffix);
    PathBuf::from(sidecar)
}

fn batch_timestamp<T: std::str::FromStr>(name: &str) -> Option<T> {
    let (timestamp, identity) = name.split_once('-')?;
    Uuid::parse_str(identity).ok()?;
    timestamp.parse().ok()
}

fn prune_backups(directory: &Path) -> Result<()> {
    let mut backups = Vec::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name();
        let Some(timestamp) = name
            .to_str()
            .and_then(|name| name.strip_prefix("snapshot-"))
            .and_then(|name| name.strip_suffix(".sqlite3"))
            .and_then(batch_timestamp::<u128>)
        else {
            continue;
        };
        backups.push((timestamp, entry.path()));
    }
    backups.sort_by(|left, right| right.cmp(left));
    let mut days = HashSet::new();
    for (index, (timestamp, path)) in backups.iter().enumerate() {
        let day = timestamp / (24 * 60 * 60 * 1_000_000_000);
        let keep_daily = days.len() < DAILY_BACKUPS && days.insert(day);
        if index >= RECENT_BACKUPS && !keep_daily {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

struct PendingBackup(PathBuf);

impl Drop for PendingBackup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
