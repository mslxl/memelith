use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use rusqlite::{ErrorCode, Params, Row, ToSql, TransactionBehavior, config::DbConfig};

pub(crate) struct Connection {
    inner: rusqlite::Connection,
    failed: Arc<AtomicBool>,
}

pub(crate) trait ConnectionAccess {
    fn raw(&self) -> &rusqlite::Connection;
    fn failure_flag(&self) -> &Arc<AtomicBool>;

    fn ensure_healthy(&self) -> rusqlite::Result<()> {
        ensure_healthy(self.failure_flag())
    }

    fn execute<P: Params>(&self, sql: &str, params: P) -> rusqlite::Result<usize> {
        self.ensure_healthy()?;
        observe(
            self.raw(),
            self.failure_flag(),
            self.raw().execute(sql, params),
        )
    }

    fn execute_batch(&self, sql: &str) -> rusqlite::Result<()> {
        self.ensure_healthy()?;
        observe(
            self.raw(),
            self.failure_flag(),
            self.raw().execute_batch(sql),
        )
    }

    fn query_row<T, P, F>(&self, sql: &str, params: P, map: F) -> rusqlite::Result<T>
    where
        P: Params,
        F: FnOnce(&Row<'_>) -> rusqlite::Result<T>,
    {
        self.ensure_healthy()?;
        observe(
            self.raw(),
            self.failure_flag(),
            self.raw().query_row(sql, params, map),
        )
    }

    fn prepare(&self, sql: &str) -> rusqlite::Result<Statement<'_>> {
        self.ensure_healthy()?;
        let inner = observe(self.raw(), self.failure_flag(), self.raw().prepare(sql))?;
        Ok(Statement {
            inner,
            connection: self.raw(),
            failed: self.failure_flag(),
        })
    }

    fn pragma_update<V: ToSql>(
        &self,
        schema: Option<&str>,
        name: &str,
        value: V,
    ) -> rusqlite::Result<()> {
        self.ensure_healthy()?;
        observe(
            self.raw(),
            self.failure_flag(),
            self.raw().pragma_update(schema, name, value),
        )
    }

    fn pragma_query_value<T, F>(
        &self,
        schema: Option<&str>,
        name: &str,
        map: F,
    ) -> rusqlite::Result<T>
    where
        F: FnOnce(&Row<'_>) -> rusqlite::Result<T>,
    {
        self.ensure_healthy()?;
        observe(
            self.raw(),
            self.failure_flag(),
            self.raw().pragma_query_value(schema, name, map),
        )
    }

    fn pragma_update_and_check<T, F, V>(
        &self,
        schema: Option<&str>,
        name: &str,
        value: V,
        map: F,
    ) -> rusqlite::Result<T>
    where
        F: FnOnce(&Row<'_>) -> rusqlite::Result<T>,
        V: ToSql,
    {
        self.ensure_healthy()?;
        observe(
            self.raw(),
            self.failure_flag(),
            self.raw().pragma_update_and_check(schema, name, value, map),
        )
    }
}

impl Connection {
    pub(crate) fn open(path: &Path) -> rusqlite::Result<Self> {
        let inner = rusqlite::Connection::open(path)?;
        // A failed startup check must not checkpoint or remove the evidence on close.
        inner.set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, true)?;
        Ok(Self {
            inner,
            failed: Arc::new(AtomicBool::new(false)),
        })
    }

    pub(crate) fn allow_checkpoint_on_close(&self) -> rusqlite::Result<()> {
        self.ensure_healthy()?;
        self.inner
            .set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, false)?;
        Ok(())
    }

    pub(crate) fn busy_timeout(&self, timeout: Duration) -> rusqlite::Result<()> {
        self.inner.busy_timeout(timeout)
    }

    pub(crate) fn transaction(&mut self) -> rusqlite::Result<Transaction<'_>> {
        self.transaction_with_behavior(TransactionBehavior::Deferred)
    }

    pub(crate) fn transaction_with_behavior(
        &mut self,
        behavior: TransactionBehavior,
    ) -> rusqlite::Result<Transaction<'_>> {
        self.ensure_healthy()?;
        let inner = observe(
            &self.inner,
            &self.failed,
            rusqlite::Transaction::new_unchecked(&self.inner, behavior),
        )?;
        Ok(Transaction {
            inner,
            failed: self.failed.clone(),
        })
    }

    pub(crate) fn unchecked_transaction(&self) -> rusqlite::Result<Transaction<'_>> {
        self.ensure_healthy()?;
        let inner = observe(
            &self.inner,
            &self.failed,
            self.inner.unchecked_transaction(),
        )?;
        Ok(Transaction {
            inner,
            failed: self.failed.clone(),
        })
    }

    pub(crate) fn total_changes(&self) -> u64 {
        self.inner.total_changes()
    }

    pub(crate) fn path(&self) -> Option<&Path> {
        self.inner
            .path()
            .filter(|path| !path.is_empty())
            .map(Path::new)
    }
}

impl ConnectionAccess for Connection {
    fn raw(&self) -> &rusqlite::Connection {
        &self.inner
    }
    fn failure_flag(&self) -> &Arc<AtomicBool> {
        &self.failed
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        if self.failed.load(Ordering::Acquire) {
            let _ = self
                .inner
                .set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, true);
        }
    }
}

pub(crate) struct Transaction<'conn> {
    inner: rusqlite::Transaction<'conn>,
    failed: Arc<AtomicBool>,
}

impl Transaction<'_> {
    pub(crate) fn commit(self) -> rusqlite::Result<()> {
        self.execute_batch("COMMIT")
    }
}

impl ConnectionAccess for Transaction<'_> {
    fn raw(&self) -> &rusqlite::Connection {
        &self.inner
    }
    fn failure_flag(&self) -> &Arc<AtomicBool> {
        &self.failed
    }
}

pub(crate) struct Statement<'conn> {
    inner: rusqlite::Statement<'conn>,
    connection: &'conn rusqlite::Connection,
    failed: &'conn Arc<AtomicBool>,
}

impl Statement<'_> {
    pub(crate) fn query_map<T, P, F>(
        &mut self,
        params: P,
        map: F,
    ) -> rusqlite::Result<MappedRows<'_, F>>
    where
        P: Params,
        F: FnMut(&Row<'_>) -> rusqlite::Result<T>,
    {
        ensure_healthy(self.failed)?;
        let inner = observe(
            self.connection,
            self.failed,
            self.inner.query_map(params, map),
        )?;
        Ok(MappedRows {
            inner,
            connection: self.connection,
            failed: self.failed,
            finished: false,
        })
    }
}

pub(crate) struct MappedRows<'stmt, F> {
    inner: rusqlite::MappedRows<'stmt, F>,
    connection: &'stmt rusqlite::Connection,
    failed: &'stmt Arc<AtomicBool>,
    finished: bool,
}

impl<T, F> Iterator for MappedRows<'_, F>
where
    F: FnMut(&Row<'_>) -> rusqlite::Result<T>,
{
    type Item = rusqlite::Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        if let Err(error) = ensure_healthy(self.failed) {
            self.finished = true;
            return Some(Err(error));
        }
        // Bad pages can surface while stepping later rows, after prepare has succeeded.
        self.inner
            .next()
            .map(|result| observe(self.connection, self.failed, result))
    }
}

fn ensure_healthy(failed: &AtomicBool) -> rusqlite::Result<()> {
    if failed.load(Ordering::Acquire) {
        return Err(rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_CORRUPT),
            Some("数据库已检测到损坏，已停止访问以保护数据；请修复数据库后重新打开".to_owned()),
        ));
    }
    Ok(())
}

fn is_corruption(error: &rusqlite::Error) -> bool {
    matches!(
        error.sqlite_error_code(),
        Some(ErrorCode::DatabaseCorrupt | ErrorCode::NotADatabase)
    )
}

fn mark_corrupt(connection: &rusqlite::Connection, failed: &AtomicBool) {
    failed.store(true, Ordering::Release);
    let _ = connection.set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, true);
}

fn observe<T>(
    connection: &rusqlite::Connection,
    failed: &AtomicBool,
    result: rusqlite::Result<T>,
) -> rusqlite::Result<T> {
    if let Err(error) = &result
        && is_corruption(error)
    {
        mark_corrupt(connection, failed);
    }
    result
}
