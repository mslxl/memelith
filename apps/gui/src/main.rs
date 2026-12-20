mod input;
mod model_download;
mod search;
mod settings;
mod telegram;
mod vlm;

use std::{
    collections::{HashMap, HashSet},
    io::Cursor,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, mpsc},
    time::{Duration, Instant},
};

use gpui::{
    AnyElement, App, Application, Bounds, BoxShadow, Context, Corner, DevicePixels, Div, Element,
    ElementId, Entity, Focusable, FontWeight, GlobalElementId, InspectorElementId, KeyBinding,
    LayoutId, ListSizingBehavior, MouseButton, MouseDownEvent, ObjectFit, PathPromptOptions,
    Pixels, Point, PromptButton, PromptLevel, ScrollStrategy, SharedString, Stateful, Style,
    StyleRefinement, UniformListScrollHandle, Window, WindowBackgroundAppearance, WindowBounds,
    WindowControlArea, WindowOptions, actions, anchored, deferred, div, hsla, img,
    linear_color_stop, linear_gradient, point, prelude::*, px, relative, rgb, rgba, size,
    uniform_list,
};
use input::{TextChanged, TextInput};
use memelith_clip::{ClipModel, ExecutionPolicy};
use memelith_core::{
    APPLICATION_NAME, CollectorContent, CollectorDuplicate, CollectorItem, DatabaseOpenStage,
    ImageType, Meme, MemeContent, MemeDatabase, MemePack, NewMeme, NewMemeContent,
    NewMemeFromCollector, NewMemePack, NewTag, SemanticMemeMatch, SimilarMemeImage, Tag,
};
use thiserror::Error;
use uuid::Uuid;
use waifu_sensor::{
    BuiltinAssets as WaifuBuiltinAssets, CharacterMatch, ExecutionPolicy as WaifuExecutionPolicy,
    MlDanbooruTagger, ModelManager as WaifuModelManager, WaifuSensor,
};

const INBOX_NAME: &str = "Inbox";
const DUPLICATE_IMAGE_MAX_COSINE_DISTANCE: f32 = 0.05;
const MAX_TAG_SUGGESTIONS: usize = 6;
const LIBRARY_PAGE_SIZE: usize = 96;
const WAIFU_SENSOR_DATABASE_FILENAME: &str = "waifu-sensor.sqlite3";

// The GUI and Telegram bot deliberately share this single connection. Every
// database operation must hold the mutex only for the duration of the
// operation, so SQLite never sees competing connections from this process.
pub(crate) type SharedDatabase = Arc<Mutex<MemeDatabase>>;

static BLURRED_PREVIEW_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<gpui::RenderImage>>>> =
    OnceLock::new();
static VIDEO_PLAYBACK_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<VideoPlayback>>>> =
    OnceLock::new();

#[cfg(target_os = "macos")]
struct VideoFrame {
    width: usize,
    height: usize,
    pixel_buffer: core_video::pixel_buffer::CVPixelBuffer,
}

// CoreVideo pixel buffers are reference-counted and are designed to move
// between capture/decode and render threads. The mutex around the current
// frame synchronizes replacement while GPUI retains the cloned buffer.
#[cfg(target_os = "macos")]
unsafe impl Send for VideoFrame {}
#[cfg(target_os = "macos")]
unsafe impl Sync for VideoFrame {}

struct VideoPlayback {
    #[cfg(target_os = "macos")]
    frame: Mutex<Option<Arc<VideoFrame>>>,
}

impl VideoPlayback {
    fn new(path: PathBuf) -> Arc<Self> {
        let playback = Arc::new(Self {
            #[cfg(target_os = "macos")]
            frame: Mutex::new(None),
        });
        let worker = Arc::clone(&playback);
        std::thread::Builder::new()
            .name("memelith-video".to_owned())
            .spawn(move || decode_video(path, worker))
            .ok();
        playback
    }

    #[cfg(target_os = "macos")]
    fn current_frame(&self) -> Option<Arc<VideoFrame>> {
        self.frame.lock().ok()?.clone()
    }
}

actions!(
    memelith,
    [
        FocusNext,
        FocusPrevious,
        ConfirmTextContent,
        CancelTextComposer
    ]
);

// Apple 系统色板（浅色外观）
const ACCENT: u32 = 0x007aff; // systemBlue
const ACCENT_HOVER: u32 = 0x0070e8;
const ACCENT_PRESS: u32 = 0x0063cc;
const SUCCESS: u32 = 0x34c759; // systemGreen
const WARNING: u32 = 0xff9500; // systemOrange
const DANGER: u32 = 0xff3b30; // systemRed
const INK: u32 = 0x1d1d1f; // label
const LABEL_2: u32 = 0x3c3c4399; // secondaryLabel
const LABEL_3: u32 = 0x3c3c4366; // tertiaryLabel
const SEP: u32 = 0x3c3c431f; // 分组内的发丝分隔线

// 液态玻璃材质：根层完全透出窗口模糊底；侧边栏是低不透明度的活性玻璃，
// 内容面板近白高亮，卡片几乎不透明——亮度层级避免白色互叠成灰
const SIDEBAR_GLASS: u32 = 0xffffff8c;
const CONTENT_BG: u32 = 0xfbfafde8;
const GLASS_CARD: u32 = 0xfffffff2; // 分组 / 卡片
const GLASS_STRONG: u32 = 0xffffffff; // 选中 / hover 提亮
const EDGE_DARK: u32 = 0x00000010; // 卡片与控件的定义边

fn card_shadow() -> Vec<BoxShadow> {
    vec![
        BoxShadow {
            color: hsla(0., 0., 0., 0.06),
            offset: point(px(0.), px(2.)),
            blur_radius: px(8.),
            spread_radius: px(-1.),
        },
        BoxShadow {
            color: hsla(0., 0., 0., 0.04),
            offset: point(px(0.), px(0.5)),
            blur_radius: px(1.),
            spread_radius: px(0.),
        },
    ]
}

fn control_shadow() -> Vec<BoxShadow> {
    vec![BoxShadow {
        color: hsla(0., 0., 0., 0.10),
        offset: point(px(0.), px(1.)),
        blur_radius: px(2.5),
        spread_radius: px(0.),
    }]
}

fn accent_fill() -> gpui::Background {
    linear_gradient(
        180.,
        linear_color_stop(rgb(0x2b8fff), 0.),
        linear_color_stop(rgb(ACCENT), 1.),
    )
}

/// 玻璃卡片：亮白浮层 + 极浅定义边 + 轻投影
fn glass_card() -> Div {
    div()
        .rounded(px(14.))
        .bg(rgba(GLASS_CARD))
        .border_1()
        .border_color(rgba(EDGE_DARK))
        .shadow(card_shadow())
}

/// 分组列表容器，对应 macOS 设置里的 inset group
fn glass_group() -> Div {
    glass_card().rounded(px(12.)).overflow_hidden()
}

fn group_row() -> Div {
    div()
        .min_h(px(44.))
        .px_4()
        .py_3()
        .flex()
        .items_center()
        .gap_4()
}

fn hairline() -> Div {
    div().h(px(1.)).ml_4().bg(rgba(SEP))
}

fn section_header(label: impl Into<SharedString>) -> Div {
    div()
        .px_2()
        .pb_2()
        .text_size(px(13.))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(rgba(LABEL_2))
        .child(label.into())
}

/// 主操作按钮：macOS 强调色胶囊（小尺寸、平光、细阴影）
fn primary_pill(id: impl Into<ElementId>) -> Stateful<Div> {
    div()
        .id(id)
        .h(px(28.))
        .px_4()
        .flex()
        .items_center()
        .justify_center()
        .rounded_full()
        .bg(accent_fill())
        .text_color(rgb(0xffffff))
        .text_size(px(13.))
        .font_weight(FontWeight::SEMIBOLD)
        .cursor_pointer()
        .tab_index(0)
        .focus(|style| style.border_2().border_color(rgb(ACCENT)))
        .shadow(control_shadow())
        .hover(|style| style.bg(rgb(ACCENT_HOVER)))
        .active(|style| style.bg(rgb(ACCENT_PRESS)))
}

/// 次级按钮：macOS bordered 白胶囊
fn glass_pill(id: impl Into<ElementId>) -> Stateful<Div> {
    div()
        .id(id)
        .h(px(28.))
        .px_4()
        .flex()
        .items_center()
        .justify_center()
        .rounded_full()
        .bg(rgba(0xffffffd9))
        .border_1()
        .border_color(rgba(EDGE_DARK))
        .text_color(rgb(INK))
        .text_size(px(13.))
        .font_weight(FontWeight::MEDIUM)
        .cursor_pointer()
        .tab_index(0)
        .focus(|style| style.border_2().border_color(rgb(ACCENT)))
        .shadow(control_shadow())
        .hover(|style| style.bg(rgb(0xffffff)))
        .active(|style| style.bg(rgba(0xeceaf0f5)))
}

/// 无边框圆形图标按钮（如移除），hover 才浮现底色
fn icon_button(id: impl Into<ElementId>) -> Stateful<Div> {
    div()
        .id(id)
        .size(px(22.))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded_full()
        .text_color(rgba(LABEL_2))
        .text_xs()
        .cursor_pointer()
        .tab_index(0)
        .focus(|style| style.bg(rgba(0x007aff1f)).text_color(rgb(INK)))
        .hover(|style| style.bg(rgba(0x3c3c4314)).text_color(rgb(INK)))
        .active(|style| style.bg(rgba(0x3c3c4326)))
}

fn carousel_button(id: impl Into<ElementId>) -> Stateful<Div> {
    div()
        .id(id)
        .size(px(34.))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded_full()
        .bg(rgba(0xffffffdc))
        .border_1()
        .border_color(rgba(EDGE_DARK))
        .shadow(control_shadow())
        .text_color(rgb(INK))
        .text_size(px(22.))
        .cursor_pointer()
        .tab_index(0)
        .focus(|style| style.border_2().border_color(rgb(ACCENT)))
        .hover(|style| style.bg(rgb(0xffffff)))
        .active(|style| style.bg(rgba(0xeceaf0f5)))
}

fn content_action_button(id: impl Into<ElementId>, prominent: bool) -> Stateful<Div> {
    div()
        .id(id)
        .h(px(32.))
        .px_3()
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .gap_2()
        .rounded(px(8.))
        .border_1()
        .border_color(rgba(EDGE_DARK))
        .text_size(px(13.))
        .font_weight(FontWeight::MEDIUM)
        .cursor_pointer()
        .tab_index(0)
        .when(prominent, |button| {
            button
                .bg(rgba(0x007aff14))
                .text_color(rgb(ACCENT))
                .hover(|style| style.bg(rgba(0x007aff20)))
                .active(|style| style.bg(rgba(0x007aff2e)))
        })
        .when(!prominent, |button| {
            button
                .bg(rgba(0xffffffd9))
                .text_color(rgb(INK))
                .hover(|style| style.bg(rgb(0xffffff)))
                .active(|style| style.bg(rgba(0xeceaf0f5)))
        })
        .focus(|style| style.border_2().border_color(rgb(ACCENT)))
}

fn checkbox(id: impl Into<ElementId>, checked: bool) -> Stateful<Div> {
    div()
        .id(id)
        .size(px(16.))
        .flex_none()
        .rounded(px(4.))
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .when(checked, |style| {
            style
                .bg(rgb(ACCENT))
                .text_color(rgb(0xffffff))
                .text_size(px(11.))
                .font_weight(FontWeight::BOLD)
                .child("\u{2713}")
        })
        .when(!checked, |style| {
            style
                .bg(rgb(0xffffff))
                .border_1()
                .border_color(rgba(EDGE_DARK))
        })
}

fn toggle_switch(id: impl Into<ElementId>, checked: bool) -> Stateful<Div> {
    div()
        .id(id)
        .w(px(38.))
        .h(px(22.))
        .p(px(2.))
        .flex_none()
        .flex()
        .items_center()
        .rounded_full()
        .cursor_pointer()
        .when(checked, |style| {
            style
                .justify_end()
                .bg(rgb(ACCENT))
                .child(div().size(px(18.)).rounded_full().bg(rgb(0xffffff)))
        })
        .when(!checked, |style| {
            style
                .justify_start()
                .bg(rgba(0x00000026))
                .child(div().size(px(18.)).rounded_full().bg(rgb(0xffffff)))
        })
}

fn context_menu() -> Div {
    div()
        .min_w(px(180.))
        .p(px(5.))
        .rounded(px(12.))
        .bg(rgba(GLASS_CARD))
        .border_1()
        .border_color(rgba(EDGE_DARK))
        .shadow(card_shadow())
        .flex()
        .flex_col()
}

fn context_menu_item(id: impl Into<ElementId>, label: &'static str) -> Stateful<Div> {
    div()
        .id(id)
        .h(px(28.))
        .px_3()
        .rounded(px(8.))
        .flex()
        .items_center()
        .text_size(px(13.))
        .text_color(rgb(INK))
        .cursor_pointer()
        .tab_index(0)
        .focus(|style| style.bg(rgb(ACCENT)).text_color(rgb(0xffffff)))
        .hover(|style| style.bg(rgb(ACCENT)).text_color(rgb(0xffffff)))
        .child(label)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Page {
    Collector,
    Add,
    All,
    MemePacks,
    Semantics,
    Settings,
}

impl Page {
    const fn label(self) -> &'static str {
        match self {
            Self::Collector => "Collector",
            Self::Add => "添加",
            Self::All => "全部",
            Self::MemePacks => "MemePack",
            Self::Semantics => "语义审核",
            Self::Settings => "设置",
        }
    }

    const fn icon(self) -> &'static str {
        match self {
            Self::Collector => "\u{25c8}",
            Self::Add => "＋",
            Self::All => "▦",
            Self::MemePacks => "▤",
            Self::Semantics => "✓",
            Self::Settings => "⚙\u{fe0e}",
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Collector => 0,
            Self::Add => 1,
            Self::All => 2,
            Self::MemePacks => 3,
            Self::Semantics => 5,
            Self::Settings => 4,
        }
    }
}

#[derive(Clone, Debug)]
enum DraftContent {
    Image {
        manual_type: Option<ImageType>,
        path: PathBuf,
        similar_images: Vec<SimilarMemeImage>,
        collector_item_id: Option<Uuid>,
    },
    Motion {
        manual_type: Option<ImageType>,
        collector_item_id: Uuid,
        media_path: PathBuf,
        preview_path: Option<PathBuf>,
    },
    Text {
        text: String,
        collector_item_id: Option<Uuid>,
    },
}

impl DraftContent {
    fn manual_type(&self) -> Option<ImageType> {
        match self {
            Self::Image { manual_type, .. } | Self::Motion { manual_type, .. } => *manual_type,
            Self::Text { .. } => None,
        }
    }

    fn set_manual_type(&mut self, image_type: ImageType) {
        match self {
            Self::Image { manual_type, .. } | Self::Motion { manual_type, .. } => {
                *manual_type = Some(image_type)
            }
            Self::Text { .. } => {}
        }
    }

    fn collector_item_id(&self) -> Option<Uuid> {
        match self {
            Self::Image {
                collector_item_id, ..
            }
            | Self::Text {
                collector_item_id, ..
            } => *collector_item_id,
            Self::Motion {
                collector_item_id, ..
            } => Some(*collector_item_id),
        }
    }

    fn is_image(&self) -> bool {
        matches!(self, Self::Image { .. } | Self::Motion { .. })
    }

    fn image_path(&self) -> Option<&Path> {
        match self {
            Self::Image { path, .. } => Some(path),
            Self::Motion { preview_path, .. } => preview_path.as_deref(),
            Self::Text { .. } => None,
        }
    }
}

#[derive(Clone, Debug)]
enum Notice {
    Info(String),
    Success(String),
    Warning(String),
    Error(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum TelegramRuntimeState {
    Stopped,
    Starting,
    Running,
    Stopping,
    Failed(String),
}

#[derive(Clone, Debug)]
enum ModelSetupState {
    Checking,
    Downloading(model_download::ModelInstallProgress),
    Ready,
    Failed(String),
}

enum ModelSetupMessage {
    Progress(model_download::ModelInstallProgress),
    Finished(Result<model_download::InstalledModels, String>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StorageOpenPhase {
    LoadingModel,
    Database(DatabaseOpenStage),
    LoadingLibrary,
}

impl From<DatabaseOpenStage> for StorageOpenPhase {
    fn from(stage: DatabaseOpenStage) -> Self {
        Self::Database(stage)
    }
}

impl StorageOpenPhase {
    fn fraction(self) -> f32 {
        match self {
            Self::LoadingModel => 0.08,
            Self::Database(DatabaseOpenStage::PreparingStorage) => 0.16,
            Self::Database(DatabaseOpenStage::CreatingBackup) => 0.32,
            Self::Database(DatabaseOpenStage::Initializing) => 0.50,
            Self::Database(DatabaseOpenStage::Recovering) => 0.66,
            Self::Database(DatabaseOpenStage::Cleaning) => 0.80,
            Self::LoadingLibrary => 0.94,
        }
    }

    fn status(self) -> &'static str {
        match self {
            Self::LoadingModel => "正在加载本地模型",
            Self::Database(DatabaseOpenStage::PreparingStorage) => "正在检查存储位置",
            Self::Database(DatabaseOpenStage::CreatingBackup) => "正在创建数据库保护快照",
            Self::Database(DatabaseOpenStage::Initializing) => "正在配置并迁移数据库",
            Self::Database(DatabaseOpenStage::Recovering) => "正在恢复中断任务",
            Self::Database(DatabaseOpenStage::Cleaning) => "正在清理暂存和孤立媒体",
            Self::LoadingLibrary => "正在读取资料库",
        }
    }

    fn detail(self) -> &'static str {
        match self {
            Self::LoadingModel => "准备 CLIP 模型，用于图片特征和语义搜索。",
            Self::Database(DatabaseOpenStage::PreparingStorage) => {
                "确认数据库、媒体目录和临时目录可用。"
            }
            Self::Database(DatabaseOpenStage::CreatingBackup) => {
                "复制一份独立的数据库快照到 .backups。"
            }
            Self::Database(DatabaseOpenStage::Initializing) => {
                "优先启用 WAL；存储不支持时自动使用 DELETE。"
            }
            Self::Database(DatabaseOpenStage::Recovering) => "检查语义处理队列和未完成任务。",
            Self::Database(DatabaseOpenStage::Cleaning) => "把可恢复文件移入隔离区，避免直接删除。",
            Self::LoadingLibrary => "载入 Meme、标签和 Collector 内容。",
        }
    }
}

enum StorageOpenMessage {
    Progress(StorageOpenPhase),
    Finished(Result<OpenedLibrary, String>),
}

struct ImageAnalysisResult {
    path: PathBuf,
    result: Result<Vec<SimilarMemeImage>, String>,
}

struct ImageAnalysisBatch {
    database: SharedDatabase,
    results: Vec<ImageAnalysisResult>,
}

struct SemanticSearchBatch {
    database: SharedDatabase,
    result: Result<(Vec<SemanticMemeMatch>, Vec<String>), String>,
}

enum SemanticSearchDatabase {
    Ready(SharedDatabase),
    Unavailable,
    Cancelled,
}

struct CollectorImportResult {
    label: String,
    result: Result<CollectorItem, String>,
}

struct CollectorImportBatch {
    database: SharedDatabase,
    results: Vec<CollectorImportResult>,
}

#[derive(Clone, Copy)]
struct CollectorContextMenu {
    item_id: Uuid,
    position: Point<Pixels>,
}

struct CharacterDetectionResult {
    path: PathBuf,
    result: Result<Option<CharacterMatch>, String>,
}

struct CharacterDetectionBatch {
    sensor: WaifuSensor,
    results: Vec<CharacterDetectionResult>,
}

#[derive(Debug, Error)]
enum UiError {
    #[error("无法加载 embedding 模型：{0}")]
    Clip(#[from] memelith_clip::Error),

    #[error("无法访问 Meme 数据库：{0}")]
    Database(#[from] memelith_core::Error),
}

struct OpenedLibrary {
    database: SharedDatabase,
    inbox_id: Uuid,
    memes: Vec<Meme>,
    meme_tags: HashMap<Uuid, Vec<Tag>>,
    meme_packs: Vec<MemePack>,
    pack_names: HashMap<Uuid, String>,
    tags: Vec<Tag>,
    collector_items: Vec<CollectorItem>,
    memes_has_more: bool,
    collector_has_more: bool,
}

struct LibrarySnapshot {
    memes: Vec<Meme>,
    meme_tags: HashMap<Uuid, Vec<Tag>>,
    meme_packs: Vec<MemePack>,
    pack_names: HashMap<Uuid, String>,
    tags: Vec<Tag>,
    collector_items: Vec<CollectorItem>,
    memes_has_more: bool,
    collector_has_more: bool,
}

struct MemelithView {
    database: Option<SharedDatabase>,
    waifu_sensor: Option<WaifuSensor>,
    installed_models: Option<model_download::InstalledModels>,
    model_setup_state: ModelSetupState,
    pending_storage: Option<(PathBuf, bool)>,
    storage_root: Option<PathBuf>,
    inbox_id: Option<Uuid>,
    page: Page,
    memes: Vec<Meme>,
    meme_tags: HashMap<Uuid, Vec<Tag>>,
    meme_packs: Vec<MemePack>,
    pack_names: HashMap<Uuid, String>,
    tags: Vec<Tag>,
    collector_items: Vec<CollectorItem>,
    collector_refresh_pending: bool,
    selected_collector_items: HashSet<Uuid>,
    draft_contents: Vec<DraftContent>,
    active_draft_image: usize,
    composing_text: bool,
    name_input: Entity<TextInput>,
    description_input: Entity<TextInput>,
    tags_input: Entity<TextInput>,
    text_content_input: Entity<TextInput>,
    collector_text_input: Entity<TextInput>,
    meme_search_input: Entity<TextInput>,
    meme_search: Result<Option<search::SearchExpression>, search::SearchError>,
    semantic_search_results: Option<Vec<SemanticMemeMatch>>,
    structured_search_enabled: bool,
    semantic_search_enabled: bool,
    semantic_search_generation: u64,
    semantic_searching: bool,
    semantic_search_pending: Option<String>,
    all_scroll_handle: UniformListScrollHandle,
    collector_scroll_handle: UniformListScrollHandle,
    telegram_token_input: Entity<TextInput>,
    telegram_enabled: bool,
    telegram_applied_enabled: bool,
    telegram_token: String,
    telegram_runtime: Option<telegram::TelegramBotHandle>,
    telegram_runtime_generation: u64,
    telegram_runtime_state: TelegramRuntimeState,
    telegram_sticker_syncing: HashSet<Uuid>,
    telegram_token_error: Option<String>,
    telegram_token_revealed: bool,
    vlm_settings: settings::VlmSettings,
    vlm_base_url_input: Entity<TextInput>,
    vlm_api_key_input: Entity<TextInput>,
    vlm_model_input: Entity<TextInput>,
    vlm_reasoning_input: Entity<TextInput>,
    semantic_items: Vec<memelith_core::ImageSemantics>,
    semantic_offset: usize,
    semantic_has_more: bool,
    semantic_loading_more: bool,
    semantic_scroll_handle: UniformListScrollHandle,
    semantic_editing: Option<Uuid>,
    semantic_edit_type: ImageType,
    semantic_caption_input: Entity<TextInput>,
    semantic_tags_input: Entity<TextInput>,
    semantic_ocr_input: Entity<TextInput>,
    semantic_review_input: Entity<TextInput>,
    semantic_revision_generation: u64,
    semantic_revising: bool,
    semantic_pack_filter: Option<Uuid>,
    semantic_review_only: bool,
    semantic_type_filter: Option<ImageType>,
    semantic_status_filter: Option<String>, // "pending", "done", "failed"
    semantic_jobs_running: bool,
    semantic_job_progress: (usize, usize),
    semantic_job_queue: Vec<Uuid>,
    semantic_selected_items: HashSet<Uuid>,
    semantic_rebuild_pending: bool,
    notice: Option<Notice>,
    opening_storage: Option<StorageOpenPhase>,
    storage_open_started: Option<Instant>,
    analyzing_images: bool,
    detecting_characters: bool,
    collecting: bool,
    show_only_collector_duplicates: bool,
    collector_context_menu: Option<CollectorContextMenu>,
    refresh_generation: u64,
    refreshing: bool,
    all_offset: usize,
    all_has_more: bool,
    all_loading_more: bool,
    collector_offset: usize,
    collector_has_more: bool,
    collector_loading_more: bool,
}

impl MemelithView {
    fn new(
        saved_storage: Result<Option<PathBuf>, settings::SettingsError>,
        saved_telegram: Result<settings::TelegramSettings, settings::SettingsError>,
        saved_vlm: Result<settings::VlmSettings, settings::SettingsError>,
        cx: &mut Context<Self>,
    ) -> Self {
        let tags_input = cx.new(|cx| TextInput::new("输入 key:value，多个标签用逗号分隔", cx));
        let text_content_input = cx.new(|cx| TextInput::new("输入 Meme 文字", cx));
        let meme_search_input = cx.new(|cx| TextInput::new("搜索 Meme", cx));
        let telegram_token_input = cx.new(|cx| TextInput::new("粘贴 BotFather 提供的 token", cx));
        let vlm_base_url_input = cx.new(|cx| TextInput::new("VLM Base URL", cx));
        let vlm_api_key_input = cx.new(|cx| TextInput::new("VLM API Key", cx));
        let vlm_model_input = cx.new(|cx| TextInput::new("VLM 模型名", cx));
        let vlm_reasoning_input = cx.new(|cx| TextInput::new("思考强度（可选）", cx));
        telegram_token_input.update(cx, |input, cx| input.set_masked(true, cx));
        let (telegram_enabled, telegram_token, telegram_error) = match saved_telegram {
            Ok(settings) => (settings.enabled, settings.token, None),
            Err(error) => (false, String::new(), Some(error)),
        };
        let vlm_settings = saved_vlm.unwrap_or_default();
        vlm_base_url_input.update(cx, |input, cx| {
            input.set_text(vlm_settings.base_url.clone(), cx)
        });
        vlm_api_key_input.update(cx, |input, cx| input.set_masked(true, cx));
        vlm_api_key_input.update(cx, |input, cx| {
            input.set_text(vlm_settings.api_key.clone(), cx)
        });
        vlm_model_input.update(cx, |input, cx| {
            input.set_text(vlm_settings.model.clone(), cx)
        });
        vlm_reasoning_input.update(cx, |input, cx| {
            input.set_text(
                vlm_settings.reasoning_effort.clone().unwrap_or_default(),
                cx,
            )
        });
        if !telegram_token.is_empty() {
            let token = telegram_token.clone();
            telegram_token_input.update(cx, |input, cx| input.set_text(token, cx));
        }
        let mut view = Self {
            database: None,
            waifu_sensor: None,
            installed_models: None,
            model_setup_state: ModelSetupState::Checking,
            pending_storage: None,
            storage_root: None,
            inbox_id: None,
            page: Page::All,
            memes: Vec::new(),
            meme_tags: HashMap::new(),
            meme_packs: Vec::new(),
            pack_names: HashMap::new(),
            tags: Vec::new(),
            collector_items: Vec::new(),
            collector_refresh_pending: false,
            selected_collector_items: HashSet::new(),
            draft_contents: Vec::new(),
            active_draft_image: 0,
            composing_text: false,
            name_input: cx.new(|cx| TextInput::new("可选，例如：震惊", cx)),
            description_input: cx.new(|cx| TextInput::new("可选，补充使用场景", cx)),
            tags_input: tags_input.clone(),
            text_content_input: text_content_input.clone(),
            collector_text_input: cx.new(|cx| TextInput::new("快速收集一段文字", cx)),
            meme_search_input: meme_search_input.clone(),
            meme_search: Ok(None),
            semantic_search_results: None,
            structured_search_enabled: true,
            semantic_search_enabled: true,
            semantic_search_generation: 0,
            semantic_searching: false,
            semantic_search_pending: None,
            all_scroll_handle: UniformListScrollHandle::new(),
            collector_scroll_handle: UniformListScrollHandle::new(),
            telegram_token_input,
            telegram_enabled,
            telegram_applied_enabled: telegram_enabled,
            telegram_token,
            telegram_runtime: None,
            telegram_runtime_generation: 0,
            telegram_runtime_state: TelegramRuntimeState::Stopped,
            telegram_sticker_syncing: HashSet::new(),
            telegram_token_error: None,
            telegram_token_revealed: false,
            vlm_settings,
            vlm_base_url_input,
            vlm_api_key_input,
            vlm_model_input,
            vlm_reasoning_input,
            semantic_items: Vec::new(),
            semantic_offset: 0,
            semantic_has_more: true,
            semantic_loading_more: false,
            semantic_scroll_handle: UniformListScrollHandle::new(),
            semantic_editing: None,
            semantic_edit_type: ImageType::Unknown,
            semantic_caption_input: cx.new(|cx| TextInput::new("语义描述", cx)),
            semantic_tags_input: cx.new(|cx| TextInput::new("语义标签", cx)),
            semantic_ocr_input: cx.new(|cx| TextInput::new("图片原文", cx)),
            semantic_review_input: cx.new(|cx| TextInput::new("复审意见（可选）", cx)),
            semantic_revision_generation: 0,
            semantic_revising: false,
            semantic_pack_filter: None,
            semantic_review_only: true,
            semantic_type_filter: None,
            semantic_status_filter: None,
            semantic_jobs_running: false,
            semantic_job_progress: (0, 0),
            semantic_job_queue: Vec::new(),
            semantic_selected_items: HashSet::new(),
            semantic_rebuild_pending: false,
            notice: None,
            opening_storage: None,
            storage_open_started: None,
            analyzing_images: false,
            detecting_characters: false,
            collecting: false,
            show_only_collector_duplicates: false,
            collector_context_menu: None,
            refresh_generation: 0,
            refreshing: false,
            all_offset: 0,
            all_has_more: false,
            all_loading_more: false,
            collector_offset: 0,
            collector_has_more: false,
            collector_loading_more: false,
        };

        cx.subscribe(&tags_input, |_, _, _: &TextChanged, cx| cx.notify())
            .detach();
        cx.subscribe(&text_content_input, |_, _, _: &TextChanged, cx| cx.notify())
            .detach();
        cx.subscribe(&meme_search_input, |view, input, _: &TextChanged, cx| {
            let query = input.read(cx).text();
            view.meme_search =
                if !view.structured_search_enabled || explicit_semantic_query(&query).is_some() {
                    Ok(None)
                } else {
                    search::SearchExpression::parse(&query)
                };
            if !query.trim().is_empty() {
                view.start_full_meme_load(cx);
            }
            if let Some(query) = semantic_query_text(&query, view.semantic_search_enabled) {
                view.start_semantic_search(query.to_owned(), cx);
            } else {
                view.semantic_search_generation = view.semantic_search_generation.wrapping_add(1);
                view.semantic_search_results = None;
                view.semantic_searching = false;
                view.semantic_search_pending = None;
            }
            cx.notify();
        })
        .detach();
        cx.subscribe(
            &view.telegram_token_input.clone(),
            |view, _, _: &TextChanged, cx| {
                view.telegram_token_error = None;
                cx.notify();
            },
        )
        .detach();

        match saved_storage {
            Ok(Some(path)) => view.pending_storage = Some((path, false)),
            Ok(None) => {}
            Err(error) => {
                view.notice = Some(Notice::Error(format!("无法读取上次的存储位置：{error}")));
            }
        }
        if let Some(error) = telegram_error {
            view.notice = Some(Notice::Error(format!("无法读取 Telegram 设置：{error}")));
        }
        view.start_model_setup(cx);
        view.observe_database_maintenance(cx);
        view
    }

    fn observe_database_maintenance(&self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let mut previous_error = None;
            let mut previous_database = std::sync::Weak::new();
            loop {
                cx.background_executor()
                    .timer(Duration::from_secs(60))
                    .await;
                let database = match this.update(cx, |view, _| view.database.clone()) {
                    Ok(Some(database)) => database,
                    Ok(None) => continue,
                    Err(_) => return,
                };
                let current_database = Arc::downgrade(&database);
                if !previous_database.ptr_eq(&current_database) {
                    previous_error = None;
                    previous_database = current_database;
                }
                let handle = database.clone();
                let result = cx
                    .background_executor()
                    .spawn(async move {
                        let database = handle.lock().map_err(|_| "数据库锁已损坏".to_owned())?;
                        let result = database
                            .run_maintenance()
                            .map_err(|error| error.to_string());
                        Ok::<_, String>((result, database.access_suspended()))
                    })
                    .await;
                let (result, suspended) = match result {
                    Ok(result) => result,
                    Err(error) => (Err(error), true),
                };
                let error = result.err();
                if error == previous_error {
                    continue;
                }
                previous_error = error.clone();
                if this
                    .update(cx, |view, cx| {
                        if !view
                            .database
                            .as_ref()
                            .is_some_and(|current| Arc::ptr_eq(current, &database))
                        {
                            return;
                        }
                        if suspended {
                            view.request_telegram_stop();
                            view.semantic_job_queue.clear();
                            view.semantic_rebuild_pending = false;
                        }
                        if let Some(error) = error {
                            view.notice =
                                Some(Notice::Error(format!("数据库保护或备份失败：{error}")));
                            cx.notify();
                        }
                    })
                    .is_err()
                {
                    return;
                }
            }
        })
        .detach();
    }

    fn start_model_setup(&mut self, cx: &mut Context<Self>) {
        self.installed_models = None;
        self.model_setup_state = ModelSetupState::Checking;
        let (sender, receiver) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("memelith-model-setup".to_owned())
            .spawn(move || {
                let result = model_download::ensure_default_models(|progress| {
                    let _ = sender.send(ModelSetupMessage::Progress(progress));
                })
                .map_err(|error| error.to_string());
                let _ = sender.send(ModelSetupMessage::Finished(result));
            });
        if let Err(error) = thread {
            self.model_setup_state =
                ModelSetupState::Failed(format!("无法启动模型下载线程：{error}"));
            cx.notify();
            return;
        }

        cx.spawn(async move |this, cx| {
            loop {
                loop {
                    match receiver.try_recv() {
                        Ok(ModelSetupMessage::Progress(progress)) => {
                            if this
                                .update(cx, |view, cx| {
                                    view.model_setup_state = ModelSetupState::Downloading(progress);
                                    cx.notify();
                                })
                                .is_err()
                            {
                                return;
                            }
                        }
                        Ok(ModelSetupMessage::Finished(result)) => {
                            let _ = this
                                .update(cx, |view, cx| view.apply_model_setup_result(result, cx));
                            return;
                        }
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => {
                            let _ = this.update(cx, |view, cx| {
                                view.model_setup_state =
                                    ModelSetupState::Failed("模型下载线程意外结束".to_owned());
                                cx.notify();
                            });
                            return;
                        }
                    }
                }
                cx.background_executor()
                    .timer(Duration::from_millis(100))
                    .await;
            }
        })
        .detach();
    }

    fn apply_model_setup_result(
        &mut self,
        result: Result<model_download::InstalledModels, String>,
        cx: &mut Context<Self>,
    ) {
        match result {
            Ok(models) => {
                self.installed_models = Some(models);
                self.model_setup_state = ModelSetupState::Ready;
                if let Some((path, persist)) = self.pending_storage.take() {
                    self.activate_storage(path, persist, cx);
                }
            }
            Err(error) => {
                self.model_setup_state = ModelSetupState::Failed(error);
            }
        }
        cx.notify();
    }

    fn retry_model_setup(&mut self, _: &gpui::ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        if matches!(self.model_setup_state, ModelSetupState::Failed(_)) {
            self.start_model_setup(cx);
        }
    }

    fn start_semantic_search(&mut self, query: String, cx: &mut Context<Self>) {
        let clip_only = self.meme_search_input.read(cx).text().starts_with("clip:");
        self.semantic_search_generation = self.semantic_search_generation.wrapping_add(1);
        let generation = self.semantic_search_generation;
        self.semantic_search_pending = Some(query.clone());
        self.semantic_search_results = None;
        self.semantic_searching = true;
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(250))
                .await;
            let database = match this.update(cx, |view, _| {
                if view.semantic_search_generation != generation
                    || view.semantic_search_pending.as_deref() != Some(query.as_str())
                {
                    return SemanticSearchDatabase::Cancelled;
                }
                match view.database.clone() {
                    Some(database) => SemanticSearchDatabase::Ready(database),
                    None => SemanticSearchDatabase::Unavailable,
                }
            }) {
                Ok(SemanticSearchDatabase::Ready(database)) => database,
                Ok(SemanticSearchDatabase::Cancelled) | Err(_) => return,
                Ok(SemanticSearchDatabase::Unavailable) => {
                    let _ = this.update(cx, |view, cx| {
                        if view.semantic_search_generation == generation {
                            view.semantic_searching = false;
                        }
                        cx.notify();
                    });
                    return;
                }
            };
            let completed_query = query.clone();
            let batch = cx
                .background_executor()
                .spawn(async move {
                    let result = database
                        .lock()
                        .map_err(|_| "数据库锁已损坏".to_owned())
                        .and_then(|mut database| {
                            let clip = database
                                .search_memes_semantic(&query, 48)
                                .map_err(|error| error.to_string());
                            let vlm = if clip_only {
                                Ok(Vec::new())
                            } else {
                                database
                                    .search_vlm_semantics(&query, 48)
                                    .map_err(|error| error.to_string())
                            };
                            Ok(search::merge_semantic_results(clip, vlm, 48))
                        });
                    SemanticSearchBatch { database, result }
                })
                .await;
            let _ = this.update(cx, |view, cx| {
                if view.semantic_search_generation != generation
                    || !view
                        .database
                        .as_ref()
                        .is_some_and(|database| Arc::ptr_eq(database, &batch.database))
                {
                    cx.notify();
                    return;
                }
                view.semantic_searching = false;
                view.semantic_search_pending = Some(completed_query);
                match batch.result {
                    Ok((results, errors)) => {
                        view.semantic_search_results = Some(results);
                        if !errors.is_empty() {
                            view.notice = Some(Notice::Error(format!(
                                "部分语义索引不可用：{}",
                                errors.join("; ")
                            )));
                        }
                    }
                    Err(error) => {
                        view.semantic_search_results = Some(Vec::new());
                        view.notice = Some(Notice::Error(format!("语义搜索失败：{error}")));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn toggle_structured_search(
        &mut self,
        _: &gpui::ClickEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.structured_search_enabled = !self.structured_search_enabled;
        if !self.structured_search_enabled {
            self.meme_search = Ok(None);
        } else {
            let query = self.meme_search_input.read(cx).text();
            self.meme_search = if explicit_semantic_query(&query).is_some() {
                Ok(None)
            } else {
                search::SearchExpression::parse(&query)
            };
        }
        cx.notify();
    }

    fn toggle_semantic_search(
        &mut self,
        _: &gpui::ClickEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.semantic_search_enabled = !self.semantic_search_enabled;
        if !self.semantic_search_enabled {
            self.semantic_search_generation = self.semantic_search_generation.wrapping_add(1);
            self.semantic_search_results = None;
            self.semantic_search_pending = None;
            self.semantic_searching = false;
        } else {
            let query = self.meme_search_input.read(cx).text();
            if let Some(query) = semantic_query_text(&query, true) {
                self.start_semantic_search(query.to_owned(), cx);
            }
        }
        cx.notify();
    }

    fn activate_storage(&mut self, path: PathBuf, persist: bool, cx: &mut Context<Self>) {
        let Some(models) = self.installed_models.clone() else {
            self.pending_storage = Some((path, persist));
            self.notice = Some(Notice::Info("模型准备完成后会自动打开存储位置".to_owned()));
            cx.notify();
            return;
        };
        if self.opening_storage.is_some() {
            self.notice = Some(Notice::Info("正在打开存储位置".to_owned()));
            cx.notify();
            return;
        }
        self.stop_telegram_bot();
        self.opening_storage = Some(StorageOpenPhase::LoadingModel);
        self.storage_open_started = Some(Instant::now());
        self.notice = None;
        cx.notify();

        let model_directory = models.clip_directory;
        let (sender, receiver) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("memelith-open-storage".to_owned())
            .spawn(move || {
                let result = open_library(&path, &model_directory, |phase| {
                    let _ = sender.send(StorageOpenMessage::Progress(phase));
                })
                .map_err(|error| error.to_string());
                let _ = sender.send(StorageOpenMessage::Finished(result));
            });
        match thread {
            Ok(_) => self.observe_storage_open(receiver, persist, cx),
            Err(error) => {
                self.opening_storage = None;
                self.storage_open_started = None;
                self.notice = Some(Notice::Error(format!("无法启动存储位置打开线程：{error}")));
                cx.notify();
            }
        }
    }

    fn observe_storage_open(
        &self,
        receiver: mpsc::Receiver<StorageOpenMessage>,
        persist: bool,
        cx: &mut Context<Self>,
    ) {
        cx.spawn(async move |this, cx| {
            loop {
                loop {
                    match receiver.try_recv() {
                        Ok(StorageOpenMessage::Progress(phase)) => {
                            if this
                                .update(cx, |view, cx| {
                                    view.opening_storage = Some(phase);
                                    cx.notify();
                                })
                                .is_err()
                            {
                                return;
                            }
                        }
                        Ok(StorageOpenMessage::Finished(result)) => {
                            let _ = this.update(cx, |view, cx| {
                                view.apply_storage_open_result(result, persist, cx);
                            });
                            return;
                        }
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => {
                            let _ = this.update(cx, |view, cx| {
                                view.opening_storage = None;
                                view.storage_open_started = None;
                                view.notice =
                                    Some(Notice::Error("打开存储位置的线程意外结束".to_owned()));
                                cx.notify();
                            });
                            return;
                        }
                    }
                }
                cx.background_executor()
                    .timer(Duration::from_millis(250))
                    .await;
                if this.update(cx, |_, cx| cx.notify()).is_err() {
                    return;
                }
            }
        })
        .detach();
    }

    fn apply_storage_open_result(
        &mut self,
        result: Result<OpenedLibrary, String>,
        persist: bool,
        cx: &mut Context<Self>,
    ) {
        match result {
            Ok(opened) => {
                let canonical_root = opened
                    .database
                    .lock()
                    .ok()
                    .map(|database| database.storage_root().to_path_buf());
                if let Some(canonical_root) = canonical_root {
                    self.database = Some(opened.database);
                    self.semantic_jobs_running = false;
                    self.semantic_job_progress = (0, 0);
                    self.semantic_job_queue.clear();
                    self.semantic_items.clear();
                    self.semantic_editing = None;
                    self.start_semantic_rebuild(cx);
                    self.waifu_sensor = None;
                    self.storage_root = Some(canonical_root.clone());
                    self.inbox_id = Some(opened.inbox_id);
                    self.memes = opened.memes;
                    self.meme_tags = opened.meme_tags;
                    self.meme_packs = opened.meme_packs;
                    self.pack_names = opened.pack_names;
                    self.tags = opened.tags;
                    self.collector_items = opened.collector_items;
                    self.all_offset = self.memes.len();
                    self.all_has_more = opened.memes_has_more;
                    self.collector_offset = self.collector_items.len();
                    self.collector_has_more = opened.collector_has_more;
                    self.all_loading_more = false;
                    self.collector_loading_more = false;
                    self.collector_refresh_pending = false;
                    self.selected_collector_items.clear();
                    self.collector_context_menu = None;
                    self.reset_add_form(cx);
                    self.collector_text_input
                        .update(cx, |input, cx| input.reset(cx));
                    self.meme_search_input
                        .update(cx, |input, cx| input.reset(cx));
                    self.page = Page::All;
                    if persist {
                        self.notice = match settings::save_storage_root(&canonical_root) {
                            Ok(()) => Some(Notice::Success("存储位置已更新".to_owned())),
                            Err(error) => Some(Notice::Error(format!(
                                "存储已打开，但无法记住该位置：{error}"
                            ))),
                        };
                    }
                } else {
                    self.notice = Some(Notice::Error("数据库锁已损坏".to_owned()));
                }
            }
            Err(error) => {
                self.notice = Some(Notice::Error(error));
            }
        }
        if self.database.is_some() {
            self.start_telegram_bot(cx);
        }
        self.opening_storage = None;
        self.storage_open_started = None;
        cx.notify();
    }

    fn stop_telegram_bot(&mut self) {
        self.telegram_runtime_generation = self.telegram_runtime_generation.wrapping_add(1);
        if let Some(runtime) = self.telegram_runtime.take() {
            runtime.stop();
        }
        self.telegram_sticker_syncing.clear();
        self.telegram_runtime_state = TelegramRuntimeState::Stopped;
    }

    fn request_telegram_stop(&mut self) {
        if let Some(runtime) = self.telegram_runtime.as_mut() {
            runtime.request_stop();
            self.telegram_runtime_state = TelegramRuntimeState::Stopping;
        } else {
            self.telegram_runtime_state = TelegramRuntimeState::Stopped;
        }
    }

    fn start_telegram_bot(&mut self, cx: &mut Context<Self>) {
        if !self.telegram_applied_enabled {
            self.telegram_runtime_state = TelegramRuntimeState::Stopped;
            return;
        }
        if self.telegram_token.trim().is_empty() {
            let message = "未填写 Bot Token".to_owned();
            self.telegram_runtime_state = TelegramRuntimeState::Failed(message.clone());
            self.telegram_token_error = Some(message.clone());
            self.notice = Some(Notice::Error(format!("Telegram Bot 启动失败：{message}")));
            return;
        }
        let Some(database) = self.database.clone() else {
            self.telegram_runtime_state = TelegramRuntimeState::Stopped;
            return;
        };
        self.telegram_runtime_generation = self.telegram_runtime_generation.wrapping_add(1);
        let generation = self.telegram_runtime_generation;
        self.telegram_runtime_state = TelegramRuntimeState::Starting;
        let (runtime, status_receiver) =
            match telegram::TelegramBotHandle::start(self.telegram_token.clone(), database) {
                Ok(runtime) => runtime,
                Err(error) => {
                    let message = format!("无法启动 Telegram Bot 线程：{error}");
                    self.telegram_runtime_state = TelegramRuntimeState::Failed(message.clone());
                    self.notice = Some(Notice::Error(message));
                    return;
                }
            };
        self.telegram_runtime = Some(runtime);
        self.observe_telegram_status(generation, status_receiver, cx);
    }

    fn observe_telegram_status(
        &self,
        generation: u64,
        status_receiver: mpsc::Receiver<telegram::TelegramBotStatus>,
        cx: &mut Context<Self>,
    ) {
        cx.spawn(async move |this, cx| {
            loop {
                loop {
                    match status_receiver.try_recv() {
                        Ok(status) => {
                            if this
                                .update(cx, |view, cx| {
                                    view.apply_telegram_status(generation, status, cx)
                                })
                                .is_err()
                            {
                                return;
                            }
                        }
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => {
                            let _ = this.update(cx, |view, cx| {
                                view.handle_telegram_status_disconnect(generation, cx)
                            });
                            return;
                        }
                    }
                }
                cx.background_executor()
                    .timer(Duration::from_millis(100))
                    .await;
            }
        })
        .detach();
    }

    fn apply_telegram_status(
        &mut self,
        generation: u64,
        status: telegram::TelegramBotStatus,
        cx: &mut Context<Self>,
    ) {
        if generation != self.telegram_runtime_generation {
            return;
        }
        match status {
            telegram::TelegramBotStatus::Starting => {
                if self.telegram_runtime_state != TelegramRuntimeState::Stopping {
                    self.telegram_runtime_state = TelegramRuntimeState::Starting;
                }
            }
            telegram::TelegramBotStatus::Running => {
                if self.telegram_runtime_state != TelegramRuntimeState::Stopping {
                    self.telegram_runtime_state = TelegramRuntimeState::Running;
                }
                if matches!(
                    self.notice.as_ref(),
                    Some(Notice::Success(message))
                        if message == "Telegram 设置已保存，Bot 正在启动"
                ) {
                    self.notice = Some(Notice::Success("Telegram Bot 已启动".to_owned()));
                }
            }
            telegram::TelegramBotStatus::CollectorUpdated => {
                self.collector_refresh_pending = true;
                if self.database.is_some()
                    && let Err(error) = self.refresh_collector()
                {
                    self.notice = Some(Notice::Error(format!(
                        "Telegram 已更新 Collector，但刷新界面失败：{error}"
                    )));
                }
            }
            telegram::TelegramBotStatus::StickerPackSyncStarted { pack_id } => {
                self.telegram_sticker_syncing.insert(pack_id);
            }
            telegram::TelegramBotStatus::StickerPackSynced {
                pack_id,
                title,
                added,
                skipped,
                announce,
            } => {
                self.telegram_sticker_syncing.remove(&pack_id);
                if announce {
                    self.notice = Some(Notice::Success(format!(
                        "贴纸包「{title}」已更新：新增 {added} 张，跳过 {skipped} 张"
                    )));
                }
                self.start_refresh_library(cx);
                self.start_imported_vlm_jobs(pack_id, cx);
            }
            telegram::TelegramBotStatus::StickerPackSyncFailed {
                pack_id,
                message,
                announce,
                terminal,
            } => {
                if terminal {
                    self.telegram_sticker_syncing.remove(&pack_id);
                }
                if announce {
                    self.notice = Some(Notice::Error(format!("贴纸包更新失败：{message}")));
                }
            }
            telegram::TelegramBotStatus::Failed(message) => {
                self.telegram_runtime.take();
                self.telegram_sticker_syncing.clear();
                if self.telegram_runtime_state == TelegramRuntimeState::Stopping {
                    self.telegram_runtime_state = TelegramRuntimeState::Stopped;
                    if self.telegram_enabled
                        && self.telegram_applied_enabled
                        && self.telegram_token_input.read(cx).text().trim() == self.telegram_token
                    {
                        self.start_telegram_bot(cx);
                    }
                } else {
                    self.telegram_runtime_state = TelegramRuntimeState::Failed(message.clone());
                    self.notice = Some(Notice::Error(format!("Telegram Bot 启动失败：{message}")));
                }
            }
            telegram::TelegramBotStatus::Stopped => {
                self.telegram_runtime.take();
                self.telegram_sticker_syncing.clear();
                self.telegram_runtime_state = TelegramRuntimeState::Stopped;
                if self.telegram_enabled
                    && self.telegram_applied_enabled
                    && self.telegram_token_input.read(cx).text().trim() == self.telegram_token
                {
                    self.start_telegram_bot(cx);
                }
            }
        }
        cx.notify();
    }

    fn handle_telegram_status_disconnect(&mut self, generation: u64, cx: &mut Context<Self>) {
        if generation != self.telegram_runtime_generation {
            return;
        }
        match self.telegram_runtime_state {
            TelegramRuntimeState::Starting | TelegramRuntimeState::Running => {
                self.telegram_runtime.take();
                self.telegram_sticker_syncing.clear();
                let message = "Bot 线程意外退出".to_owned();
                self.telegram_runtime_state = TelegramRuntimeState::Failed(message.clone());
                self.notice = Some(Notice::Error(format!("Telegram Bot 启动失败：{message}")));
                cx.notify();
            }
            TelegramRuntimeState::Stopping => {
                self.telegram_runtime.take();
                self.telegram_sticker_syncing.clear();
                self.telegram_runtime_state = TelegramRuntimeState::Stopped;
                cx.notify();
            }
            TelegramRuntimeState::Stopped | TelegramRuntimeState::Failed(_) => {}
        }
    }

    fn telegram_settings_dirty(&self, cx: &App) -> bool {
        self.telegram_enabled != self.telegram_applied_enabled
            || self.telegram_token_input.read(cx).text().trim() != self.telegram_token
    }

    fn telegram_status_text(&self, cx: &App) -> String {
        let dirty = self.telegram_settings_dirty(cx);
        let status = match &self.telegram_runtime_state {
            TelegramRuntimeState::Stopped if !self.telegram_enabled && !dirty => {
                "已停用".to_owned()
            }
            TelegramRuntimeState::Stopped => "已停止".to_owned(),
            TelegramRuntimeState::Starting => "正在启动…".to_owned(),
            TelegramRuntimeState::Running => "正在运行".to_owned(),
            TelegramRuntimeState::Stopping => "正在停止…".to_owned(),
            TelegramRuntimeState::Failed(message) => format!("启动失败：{message}"),
        };
        if dirty {
            format!("{status} · 有未应用的更改")
        } else {
            status
        }
    }

    fn apply_telegram_settings(
        &mut self,
        _: &gpui::ClickEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let token = self.telegram_token_input.read(cx).text().trim().to_owned();
        if self.telegram_enabled && token.is_empty() {
            self.telegram_token_error = Some("启用 Bot 前需要填写 Token".to_owned());
            self.notice = Some(Notice::Error(
                "启用 Telegram Bot 前请先填写 token".to_owned(),
            ));
            self.telegram_token_input.focus_handle(cx).focus(window);
            cx.notify();
            return;
        }
        let next = settings::TelegramSettings {
            enabled: self.telegram_enabled,
            token: token.clone(),
        };
        match settings::save_telegram_settings(&next) {
            Ok(()) => {
                let restart_required = !self.telegram_applied_enabled
                    || self.telegram_token != token
                    || matches!(
                        self.telegram_runtime_state,
                        TelegramRuntimeState::Stopped
                            | TelegramRuntimeState::Stopping
                            | TelegramRuntimeState::Failed(_)
                    );
                self.telegram_applied_enabled = self.telegram_enabled;
                self.telegram_token = token;
                self.telegram_token_error = None;
                if self.telegram_enabled {
                    if restart_required {
                        self.stop_telegram_bot();
                        self.start_telegram_bot(cx);
                    }
                    match self.telegram_runtime_state {
                        TelegramRuntimeState::Starting => {
                            self.notice = Some(Notice::Success(
                                "Telegram 设置已保存，Bot 正在启动".to_owned(),
                            ));
                        }
                        TelegramRuntimeState::Running => {
                            self.notice = Some(Notice::Success(
                                "Telegram 设置已保存，Bot 正在运行".to_owned(),
                            ));
                        }
                        _ => {}
                    }
                } else {
                    self.request_telegram_stop();
                    self.notice = Some(Notice::Success(if self.telegram_runtime.is_some() {
                        "Telegram 设置已保存，Bot 正在停止".to_owned()
                    } else {
                        "Telegram 设置已保存，Bot 已停用".to_owned()
                    }));
                }
            }
            Err(error) => {
                self.notice = Some(Notice::Error(format!("无法保存 Telegram 设置：{error}")));
            }
        }
        cx.notify();
    }

    fn apply_vlm_settings(&mut self, _: &gpui::ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        let reasoning = self.vlm_reasoning_input.read(cx).text().trim().to_owned();
        let settings = settings::VlmSettings {
            base_url: self.vlm_base_url_input.read(cx).text().trim().to_owned(),
            api_key: self.vlm_api_key_input.read(cx).text().trim().to_owned(),
            model: self.vlm_model_input.read(cx).text().trim().to_owned(),
            reasoning_enabled: self.vlm_settings.reasoning_enabled,
            reasoning_effort: (!reasoning.is_empty()).then_some(reasoning),
        };
        match settings::save_vlm_settings(&settings) {
            Ok(()) => {
                self.vlm_settings = settings;
                self.notice = Some(Notice::Success("VLM 设置已保存".to_owned()));
            }
            Err(error) => self.notice = Some(Notice::Error(format!("无法保存 VLM 设置：{error}"))),
        }
        cx.notify();
    }

    fn toggle_vlm_reasoning(
        &mut self,
        _: &gpui::ClickEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.vlm_settings.reasoning_enabled = !self.vlm_settings.reasoning_enabled;
        cx.notify();
    }

    fn toggle_telegram(&mut self, _: &gpui::ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.telegram_enabled = !self.telegram_enabled;
        if !self.telegram_enabled {
            self.telegram_token_error = None;
            self.request_telegram_stop();
        } else if self.telegram_applied_enabled
            && self.telegram_token_input.read(cx).text().trim() == self.telegram_token
            && matches!(
                self.telegram_runtime_state,
                TelegramRuntimeState::Stopped | TelegramRuntimeState::Failed(_)
            )
        {
            self.start_telegram_bot(cx);
        }
        cx.notify();
    }

    fn toggle_telegram_token_visibility(
        &mut self,
        _: &gpui::ClickEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.telegram_token_revealed = !self.telegram_token_revealed;
        self.telegram_token_input.update(cx, |input, cx| {
            input.set_masked(!self.telegram_token_revealed, cx)
        });
        cx.notify();
    }

    fn choose_storage(&mut self, _: &gpui::ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.analyzing_images || self.detecting_characters || self.collecting {
            self.notice = Some(Notice::Info("内容处理完成后才能更换存储位置".to_owned()));
            cx.notify();
            return;
        }
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("选择存储位置".into()),
        });
        cx.spawn(async move |this, cx| match receiver.await {
            Ok(Ok(Some(paths))) => {
                let path = paths.into_iter().next();
                if let Some(path) = path {
                    let _ = this.update(cx, |view, cx| view.activate_storage(path, true, cx));
                }
            }
            Ok(Ok(None)) => {}
            Ok(Err(error)) => {
                let _ = this.update(cx, |view, cx| {
                    view.notice = Some(Notice::Error(format!("无法打开目录选择器：{error}")));
                    cx.notify();
                });
            }
            Err(error) => {
                let _ = this.update(cx, |view, cx| {
                    view.notice = Some(Notice::Error(format!("目录选择已中断：{error}")));
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn choose_images(&mut self, _: &gpui::ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.analyzing_images || self.detecting_characters || self.collecting {
            self.notice = Some(Notice::Info("正在处理草稿图片".to_owned()));
            cx.notify();
            return;
        }
        if self.draft_uses_collector() {
            self.notice = Some(Notice::Info(
                "来自 Collector 的项目不能再混入新的草稿内容".to_owned(),
            ));
            cx.notify();
            return;
        }
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: true,
            prompt: Some("添加图片".into()),
        });
        cx.spawn(async move |this, cx| match receiver.await {
            Ok(Ok(Some(paths))) => {
                let database = match this.update(cx, |view, cx| {
                    let database = view.database.clone();
                    if database.is_some() {
                        view.analyzing_images = true;
                        view.collector_context_menu = None;
                        view.notice = Some(Notice::Info(format!(
                            "正在计算 {} 张图片的 CLIP 特征并查重…",
                            paths.len()
                        )));
                    } else {
                        view.notice = Some(Notice::Error("数据库尚未打开".to_owned()));
                    }
                    cx.notify();
                    database
                }) {
                    Ok(Some(database)) => database,
                    Ok(None) | Err(_) => return,
                };

                let batch = cx
                    .background_executor()
                    .spawn(async move { analyze_selected_images(database, paths) })
                    .await;

                let _ = this.update(cx, |view, cx| {
                    view.database = Some(batch.database);
                    let mut duplicate_count = 0;
                    let mut errors = Vec::new();
                    for ImageAnalysisResult { path, result } in batch.results {
                        match result {
                            Ok(similar_images) => {
                                if !similar_images.is_empty() {
                                    duplicate_count += 1;
                                }
                                view.draft_contents.push(DraftContent::Image {
                                    manual_type: None,
                                    path,
                                    similar_images,
                                    collector_item_id: None,
                                });
                            }
                            Err(error) => errors.push(format!(
                                "{}：{error}",
                                path.file_name()
                                    .map(|name| name.to_string_lossy().into_owned())
                                    .unwrap_or_else(|| path.display().to_string())
                            )),
                        }
                    }
                    view.analyzing_images = false;
                    view.notice = if !errors.is_empty() {
                        Some(Notice::Error(format!(
                            "部分图片分析失败：{}",
                            errors.join("；")
                        )))
                    } else if duplicate_count > 0 {
                        Some(Notice::Warning(format!(
                            "发现 {duplicate_count} 张疑似重复图片，已在草稿中标记"
                        )))
                    } else {
                        None
                    };
                    if view.collector_refresh_pending
                        && let Err(error) = view.refresh_collector()
                    {
                        view.notice = Some(Notice::Error(format!(
                            "Telegram 已更新 Collector，但刷新界面失败：{error}"
                        )));
                    }
                    cx.notify();
                });
            }
            Ok(Ok(None)) => {}
            Ok(Err(error)) => {
                let _ = this.update(cx, |view, cx| {
                    view.notice = Some(Notice::Error(format!("无法打开图片选择器：{error}")));
                    cx.notify();
                });
            }
            Err(error) => {
                let _ = this.update(cx, |view, cx| {
                    view.notice = Some(Notice::Error(format!("图片选择已中断：{error}")));
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn choose_collector_images(
        &mut self,
        _: &gpui::ClickEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.analyzing_images || self.detecting_characters || self.collecting {
            self.notice = Some(Notice::Info("正在处理其他内容".to_owned()));
            cx.notify();
            return;
        }
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: true,
            prompt: Some("收集图片".into()),
        });
        cx.spawn(async move |this, cx| match receiver.await {
            Ok(Ok(Some(paths))) => {
                let database = match this.update(cx, |view, cx| {
                    let database = view.database.clone();
                    if database.is_some() {
                        view.collecting = true;
                        view.collector_context_menu = None;
                        view.notice = Some(Notice::Info(format!(
                            "正在分析并收集 {} 张图片…",
                            paths.len()
                        )));
                    } else {
                        view.notice = Some(Notice::Error("数据库尚未打开".to_owned()));
                    }
                    cx.notify();
                    database
                }) {
                    Ok(Some(database)) => database,
                    Ok(None) | Err(_) => return,
                };

                let batch = cx
                    .background_executor()
                    .spawn(async move { collect_selected_images(database, paths) })
                    .await;
                let _ = this.update(cx, |view, cx| {
                    view.apply_collector_import_batch(batch, false, cx)
                });
            }
            Ok(Ok(None)) => {}
            Ok(Err(error)) => {
                let _ = this.update(cx, |view, cx| {
                    view.notice = Some(Notice::Error(format!("无法打开图片选择器：{error}")));
                    cx.notify();
                });
            }
            Err(error) => {
                let _ = this.update(cx, |view, cx| {
                    view.notice = Some(Notice::Error(format!("图片选择已中断：{error}")));
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn collect_collector_text(
        &mut self,
        _: &gpui::ClickEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.analyzing_images || self.detecting_characters || self.collecting {
            self.notice = Some(Notice::Info("正在处理其他内容".to_owned()));
            cx.notify();
            return;
        }
        let text = self.collector_text_input.read(cx).text();
        if text.trim().is_empty() {
            self.notice = Some(Notice::Error("请先输入需要收集的文字".to_owned()));
            cx.notify();
            return;
        }
        let database = self.database.clone();
        let Some(database) = database else {
            self.notice = Some(Notice::Error("数据库尚未打开".to_owned()));
            cx.notify();
            return;
        };
        self.collecting = true;
        self.collector_context_menu = None;
        self.notice = Some(Notice::Info("正在分析并收集文字…".to_owned()));
        cx.notify();

        cx.spawn(async move |this, cx| {
            let batch = cx
                .background_executor()
                .spawn(async move { collect_text_item(database, text) })
                .await;
            let _ = this.update(cx, |view, cx| {
                view.apply_collector_import_batch(batch, true, cx)
            });
        })
        .detach();
    }

    fn apply_collector_import_batch(
        &mut self,
        batch: CollectorImportBatch,
        reset_text: bool,
        cx: &mut Context<Self>,
    ) {
        self.database = Some(batch.database);
        self.collecting = false;
        let mut collected = 0;
        let mut hash_duplicates = 0;
        let mut similar_duplicates = 0;
        let mut errors = Vec::new();
        for CollectorImportResult { label, result } in batch.results {
            match result {
                Ok(item) => {
                    collected += 1;
                    match item.duplicate {
                        Some(CollectorDuplicate::Hash { .. }) => hash_duplicates += 1,
                        Some(CollectorDuplicate::Similarity { .. }) => similar_duplicates += 1,
                        None => {}
                    }
                }
                Err(error) => errors.push(format!("{label}：{error}")),
            }
        }

        if reset_text && collected > 0 {
            self.collector_text_input
                .update(cx, |input, cx| input.reset(cx));
        }
        let refresh_error = self.refresh_library().err().map(|error| error.to_string());
        self.notice = if let Some(error) = refresh_error {
            Some(Notice::Error(format!(
                "内容已处理，但刷新 Collector 失败：{error}"
            )))
        } else if !errors.is_empty() {
            Some(Notice::Error(format!(
                "已收集 {collected} 项，部分内容失败：{}",
                errors.join("；")
            )))
        } else if hash_duplicates > 0 || similar_duplicates > 0 {
            Some(Notice::Warning(format!(
                "已收集 {collected} 项，其中 {hash_duplicates} 项 Hash 重复、{similar_duplicates} 项疑似重复"
            )))
        } else {
            Some(Notice::Success(format!("已收集 {collected} 项")))
        };
        cx.notify();
    }

    fn toggle_collector_filter(
        &mut self,
        _: &gpui::ClickEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.show_only_collector_duplicates = !self.show_only_collector_duplicates;
        self.collector_context_menu = None;
        cx.notify();
    }

    fn toggle_collector_item(&mut self, item_id: Uuid, cx: &mut Context<Self>) {
        let Some(item) = self
            .collector_items
            .iter()
            .find(|item| item.id == item_id)
            .cloned()
        else {
            self.notice = Some(Notice::Error("Collector 条目已经不存在".to_owned()));
            cx.notify();
            return;
        };
        if let Some(duplicate) = &item.duplicate {
            self.notice = Some(Notice::Info(match duplicate {
                CollectorDuplicate::Hash { .. } => "Hash 重复项不能添加为正式项目".to_owned(),
                CollectorDuplicate::Similarity { .. } => {
                    "请先右键选择“这不是重复”再选取此项".to_owned()
                }
            }));
        } else if self.draft_uses_collector() {
            if self.remove_collector_item_from_draft(item_id) {
                self.notice = None;
            } else {
                match self.draft_content_from_collector_item(&item) {
                    Ok(content) => {
                        self.draft_contents.push(content);
                        self.selected_collector_items.insert(item_id);
                        self.notice = None;
                    }
                    Err(message) => self.notice = Some(Notice::Error(message)),
                }
            }
        } else if !self.selected_collector_items.remove(&item_id) {
            self.selected_collector_items.insert(item_id);
            self.notice = None;
        } else {
            self.notice = None;
        }
        cx.notify();
    }

    fn draft_content_from_collector_item(
        &self,
        item: &CollectorItem,
    ) -> Result<DraftContent, String> {
        let storage_root = self
            .storage_root
            .as_ref()
            .ok_or_else(|| "存储位置尚未准备好".to_owned())?;
        match &item.content {
            CollectorContent::Image { relative_path, .. } => {
                let path = MemeDatabase::resolve_media_path_from_root(storage_root, relative_path)
                    .map_err(|error| format!("无法打开 Collector 图片：{error}"))?;
                Ok(DraftContent::Image {
                    manual_type: None,
                    path,
                    similar_images: Vec::new(),
                    collector_item_id: Some(item.id),
                })
            }
            CollectorContent::Motion {
                relative_path,
                preview_relative_path,
                ..
            } => {
                let media_path =
                    MemeDatabase::resolve_media_path_from_root(storage_root, relative_path)
                        .map_err(|error| format!("无法打开 Collector 动图：{error}"))?;
                let preview_path = preview_relative_path
                    .as_ref()
                    .map(|relative_path| {
                        MemeDatabase::resolve_media_path_from_root(storage_root, relative_path)
                            .map_err(|error| format!("无法打开 Collector 图片：{error}"))
                    })
                    .transpose()?;
                Ok(DraftContent::Motion {
                    manual_type: None,
                    collector_item_id: item.id,
                    media_path,
                    preview_path,
                })
            }
            CollectorContent::Text { text } => Ok(DraftContent::Text {
                text: text.clone(),
                collector_item_id: Some(item.id),
            }),
        }
    }

    fn remove_collector_item_from_draft(&mut self, item_id: Uuid) -> bool {
        let Some(index) = self
            .draft_contents
            .iter()
            .position(|content| content.collector_item_id() == Some(item_id))
        else {
            return false;
        };
        let removed_image_index = self.draft_contents[index].is_image().then(|| {
            self.draft_contents[..index]
                .iter()
                .filter(|content| content.is_image())
                .count()
        });
        self.draft_contents.remove(index);
        self.selected_collector_items.remove(&item_id);
        self.reconcile_active_draft_image_after_removal(removed_image_index);
        true
    }

    fn add_selected_collector_items(
        &mut self,
        _: &gpui::ClickEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.draft_uses_collector() {
            self.page = Page::Add;
            self.notice = None;
            cx.notify();
            return;
        }
        if self.show_only_collector_duplicates {
            self.notice = Some(Notice::Info(
                "请先关闭“只显示重复项”再添加所选内容".to_owned(),
            ));
            cx.notify();
            return;
        }
        if self.selected_collector_items.is_empty() {
            self.notice = Some(Notice::Info("请先选择要添加的 Collector 内容".to_owned()));
            cx.notify();
            return;
        }
        if !self.draft_contents.is_empty() {
            self.notice = Some(Notice::Warning(
                "“添加”页面已有草稿，请先保存或逐项移除后再从 Collector 添加".to_owned(),
            ));
            cx.notify();
            return;
        }
        let mut draft = Vec::new();
        for item in self.collector_items.iter().rev() {
            if !self.selected_collector_items.contains(&item.id) {
                continue;
            }
            if item.duplicate.is_some() {
                self.notice = Some(Notice::Error(format!(
                    "Collector 条目 {} 仍标记为重复",
                    item.id
                )));
                cx.notify();
                return;
            }
            match self.draft_content_from_collector_item(item) {
                Ok(content) => draft.push(content),
                Err(message) => {
                    self.notice = Some(Notice::Error(message));
                    cx.notify();
                    return;
                }
            }
        }
        if draft.is_empty() {
            self.notice = Some(Notice::Error("选中的 Collector 内容已经不存在".to_owned()));
            cx.notify();
            return;
        }
        self.reset_add_form(cx);
        self.draft_contents = draft;
        self.page = Page::Add;
        self.notice = None;
        cx.notify();
    }

    fn open_collector_context_menu(
        &mut self,
        item_id: Uuid,
        event: &MouseDownEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.analyzing_images || self.detecting_characters || self.collecting {
            self.collector_context_menu = None;
            self.notice = Some(Notice::Info(
                "内容处理完成后才能操作 Collector 条目".to_owned(),
            ));
            cx.stop_propagation();
            cx.notify();
            return;
        }
        if self.collector_items.iter().any(|item| item.id == item_id) {
            self.collector_context_menu = Some(CollectorContextMenu {
                item_id,
                position: event.position,
            });
            cx.stop_propagation();
            cx.notify();
        }
    }

    fn close_collector_context_menu(
        &mut self,
        _: &MouseDownEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.collector_context_menu = None;
        cx.notify();
    }

    fn dismiss_collector_similarity(
        &mut self,
        item_id: Uuid,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.collector_context_menu = None;
        if self.analyzing_images || self.detecting_characters || self.collecting {
            self.notice = Some(Notice::Info(
                "内容处理完成后才能操作 Collector 条目".to_owned(),
            ));
            cx.notify();
            return;
        }
        let Some(database) = self.database.clone() else {
            self.notice = Some(Notice::Error("数据库尚未打开".to_owned()));
            cx.notify();
            return;
        };
        match database
            .lock()
            .map_err(|_| memelith_core::Error::InvalidDatabase("database lock poisoned".to_owned()))
            .and_then(|mut database| database.dismiss_collector_similarity(item_id))
        {
            Ok(updated) => {
                let Some(item) = self
                    .collector_items
                    .iter_mut()
                    .find(|item| item.id == item_id)
                else {
                    self.notice = Some(Notice::Error(
                        "重复状态已更新，但界面中的条目已经不存在".to_owned(),
                    ));
                    cx.notify();
                    return;
                };
                *item = updated;
                self.notice = Some(Notice::Success("已标记为非重复内容".to_owned()));
            }
            Err(error) => {
                self.notice = Some(Notice::Error(format!("无法更新重复状态：{error}")));
            }
        }
        cx.notify();
    }

    fn request_delete_collector_item(
        &mut self,
        item_id: Uuid,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.collector_context_menu = None;
        if self.analyzing_images || self.detecting_characters || self.collecting {
            self.notice = Some(Notice::Info(
                "内容处理完成后才能操作 Collector 条目".to_owned(),
            ));
            cx.notify();
            return;
        }
        let Some(item) = self.collector_items.iter().find(|item| item.id == item_id) else {
            self.notice = Some(Notice::Error("Collector 条目已经不存在".to_owned()));
            cx.notify();
            return;
        };
        let detail = match &item.content {
            CollectorContent::Image { .. } => {
                "删除后无法从 Collector 恢复；对应的图片文件也会一并移除。"
            }
            CollectorContent::Motion { .. } => {
                "删除后无法从 Collector 恢复；对应的图片文件也会一并移除。"
            }
            CollectorContent::Text { .. } => "删除后无法从 Collector 恢复。",
        };

        let answer = window.prompt(
            PromptLevel::Warning,
            "删除这项 Collector 内容？",
            Some(detail),
            &[PromptButton::ok("删除"), PromptButton::cancel("取消")],
            cx,
        );
        cx.spawn(async move |this, cx| match answer.await {
            Ok(0) => {
                let _ = this.update(cx, |view, cx| {
                    view.delete_collector_item(item_id, cx);
                });
            }
            Ok(_) => {}
            Err(error) => {
                let _ = this.update(cx, |view, cx| {
                    view.notice = Some(Notice::Error(format!("删除确认已中断：{error}")));
                    cx.notify();
                });
            }
        })
        .detach();
        cx.notify();
    }

    fn delete_collector_item(&mut self, item_id: Uuid, cx: &mut Context<Self>) {
        let Some(database) = self.database.clone() else {
            self.notice = Some(Notice::Error("数据库尚未打开".to_owned()));
            cx.notify();
            return;
        };
        if let Err(error) = database
            .lock()
            .map_err(|_| memelith_core::Error::InvalidDatabase("database lock poisoned".to_owned()))
            .and_then(|mut database| database.delete_collector_item(item_id))
        {
            self.notice = Some(Notice::Error(format!("无法删除 Collector 条目：{error}")));
            cx.notify();
            return;
        }

        self.collector_items.retain(|item| item.id != item_id);
        self.selected_collector_items.remove(&item_id);
        let removed_image_index = self
            .draft_contents
            .iter()
            .position(|content| content.collector_item_id() == Some(item_id))
            .and_then(|removed_index| {
                self.draft_contents[removed_index].is_image().then(|| {
                    self.draft_contents[..removed_index]
                        .iter()
                        .filter(|content| content.is_image())
                        .count()
                })
            });
        let previous_draft_len = self.draft_contents.len();
        self.draft_contents
            .retain(|content| content.collector_item_id() != Some(item_id));
        self.reconcile_active_draft_image_after_removal(removed_image_index);
        let removed_from_draft = self.draft_contents.len() != previous_draft_len;
        self.notice = match self.refresh_library() {
            Ok(()) if removed_from_draft => Some(Notice::Success(
                "已删除 Collector 条目，并从添加草稿中移除".to_owned(),
            )),
            Ok(()) => Some(Notice::Success("已删除 Collector 条目".to_owned())),
            Err(error) => Some(Notice::Error(format!(
                "Collector 条目已删除，但刷新列表失败：{error}"
            ))),
        };
        cx.notify();
    }

    fn detect_characters(&mut self, _: &gpui::ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.analyzing_images || self.detecting_characters || self.collecting {
            self.notice = Some(Notice::Info("正在处理草稿图片".to_owned()));
            cx.notify();
            return;
        }
        let image_paths = self
            .draft_contents
            .iter()
            .filter_map(DraftContent::image_path)
            .map(Path::to_path_buf)
            .collect::<Vec<_>>();
        if image_paths.is_empty() {
            self.notice = Some(Notice::Error("请先添加需要识别的图片".to_owned()));
            cx.notify();
            return;
        }
        let Some(storage_root) = self.storage_root.clone() else {
            self.notice = Some(Notice::Error("存储位置尚未准备好".to_owned()));
            cx.notify();
            return;
        };
        let Some(models) = self.installed_models.as_ref() else {
            self.notice = Some(Notice::Error("模型尚未准备完成".to_owned()));
            cx.notify();
            return;
        };
        let waifu_model_path = models.waifu_model_path.clone();

        let sensor = self.waifu_sensor.take();
        self.detecting_characters = true;
        self.collector_context_menu = None;
        self.notice = Some(Notice::Info(format!(
            "正在通过 Waifu Sensor 识别 {} 张图片…",
            image_paths.len()
        )));
        cx.notify();

        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    detect_draft_characters(sensor, storage_root, waifu_model_path, image_paths)
                })
                .await;
            let _ = this.update(cx, |view, cx| {
                view.detecting_characters = false;
                match result {
                    Ok(batch) => view.apply_character_detection(batch, cx),
                    Err(error) => {
                        view.notice =
                            Some(Notice::Error(format!("Waifu Sensor 识别失败：{error}")));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn apply_character_detection(
        &mut self,
        batch: CharacterDetectionBatch,
        cx: &mut Context<Self>,
    ) {
        self.waifu_sensor = Some(batch.sensor);
        let mut characters = Vec::new();
        let mut seen = HashSet::new();
        let mut errors = Vec::new();
        for CharacterDetectionResult { path, result } in batch.results {
            match result {
                Ok(Some(character)) => {
                    if seen.insert(character.name.to_ascii_lowercase()) {
                        characters.push(character.name);
                    }
                }
                Ok(None) => {}
                Err(error) => errors.push(format!(
                    "{}：{error}",
                    path.file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_else(|| path.display().to_string())
                )),
            }
        }

        let character_tags = characters
            .iter()
            .map(|character| format!("character:{character}"))
            .collect::<Vec<_>>();
        let current_tags = self.tags_input.read(cx).text();
        let (merged_tags, added_character_tags) = merge_tags(&current_tags, &character_tags);
        let added_characters = added_character_tags
            .iter()
            .filter_map(|tag| split_tag(tag).map(|(_, value)| value.to_owned()))
            .collect::<Vec<_>>();
        if !added_characters.is_empty() {
            self.tags_input
                .update(cx, |input, cx| input.set_text(merged_tags, cx));
        }

        self.notice = if characters.is_empty() {
            if errors.is_empty() {
                Some(Notice::Info("Waifu Sensor 没有返回角色候选".to_owned()))
            } else {
                Some(Notice::Error(format!(
                    "角色识别失败：{}",
                    errors.join("；")
                )))
            }
        } else if !errors.is_empty() {
            Some(Notice::Warning(format!(
                "已识别角色：{}；部分图片处理失败：{}",
                characters.join("、"),
                errors.join("；")
            )))
        } else if added_characters.is_empty() {
            Some(Notice::Info(format!(
                "识别到角色：{}，对应标签已存在",
                characters.join("、")
            )))
        } else {
            Some(Notice::Success(format!(
                "已将角色加入 Tag：{}",
                added_characters.join("、")
            )))
        };
    }

    fn add_text_content(&mut self, _: &gpui::ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.commit_text_content(cx);
    }

    fn confirm_text_content(
        &mut self,
        _: &ConfirmTextContent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.commit_text_content(cx);
    }

    fn commit_text_content(&mut self, cx: &mut Context<Self>) {
        if self.draft_uses_collector() {
            self.notice = Some(Notice::Info(
                "来自 Collector 的项目不能再混入新的草稿内容".to_owned(),
            ));
            cx.notify();
            return;
        }
        let text = self.text_content_input.read(cx).text();
        if text.trim().is_empty() {
            self.notice = Some(Notice::Error("请先输入文字内容".to_owned()));
            cx.notify();
            return;
        }
        self.draft_contents.push(DraftContent::Text {
            text: text.trim().to_owned(),
            collector_item_id: None,
        });
        self.text_content_input
            .update(cx, |input, cx| input.reset(cx));
        self.composing_text = false;
        self.notice = None;
        cx.notify();
    }

    fn begin_text_composer(
        &mut self,
        _: &gpui::ClickEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.draft_uses_collector() {
            self.notice = Some(Notice::Info(
                "来自 Collector 的项目不能再混入新的草稿内容".to_owned(),
            ));
            cx.notify();
            return;
        }
        self.composing_text = true;
        self.notice = None;
        window.focus(&self.text_content_input.focus_handle(cx));
        cx.notify();
    }

    fn cancel_text_composer(
        &mut self,
        _: &gpui::ClickEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.dismiss_text_composer(cx);
    }

    fn cancel_text_composer_action(
        &mut self,
        _: &CancelTextComposer,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.dismiss_text_composer(cx);
    }

    fn dismiss_text_composer(&mut self, cx: &mut Context<Self>) {
        self.text_content_input
            .update(cx, |input, cx| input.reset(cx));
        self.composing_text = false;
        self.notice = None;
        cx.notify();
    }

    fn remove_draft_content(&mut self, index: usize, cx: &mut Context<Self>) {
        if self.detecting_characters {
            self.notice = Some(Notice::Info("角色识别完成后才能修改草稿内容".to_owned()));
            cx.notify();
            return;
        }
        if index >= self.draft_contents.len() {
            self.notice = Some(Notice::Error("要移除的内容已经不存在".to_owned()));
        } else {
            let removed_image_index = self.draft_contents[index].is_image().then(|| {
                self.draft_contents[..index]
                    .iter()
                    .filter(|content| content.is_image())
                    .count()
            });
            let removed = self.draft_contents.remove(index);
            if let Some(item_id) = removed.collector_item_id() {
                self.selected_collector_items.remove(&item_id);
            }
            self.reconcile_active_draft_image_after_removal(removed_image_index);
            self.notice = None;
        }
        cx.notify();
    }

    fn reconcile_active_draft_image_after_removal(&mut self, removed_image_index: Option<usize>) {
        let Some(removed_image_index) = removed_image_index else {
            return;
        };
        let remaining_images = self
            .draft_contents
            .iter()
            .filter(|content| content.is_image())
            .count();
        if remaining_images == 0 {
            self.active_draft_image = 0;
        } else if removed_image_index < self.active_draft_image {
            self.active_draft_image -= 1;
        } else if self.active_draft_image >= remaining_images {
            self.active_draft_image = remaining_images - 1;
        }
    }

    fn show_previous_draft_image(
        &mut self,
        _: &gpui::ClickEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let image_count = self
            .draft_contents
            .iter()
            .filter(|content| content.is_image())
            .count();
        if image_count <= 1 {
            return;
        }
        self.active_draft_image = if self.active_draft_image == 0 {
            image_count - 1
        } else {
            self.active_draft_image - 1
        };
        cx.notify();
    }

    fn show_next_draft_image(
        &mut self,
        _: &gpui::ClickEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let image_count = self
            .draft_contents
            .iter()
            .filter(|content| content.is_image())
            .count();
        if image_count <= 1 {
            return;
        }
        self.active_draft_image = if self.active_draft_image + 1 == image_count {
            0
        } else {
            self.active_draft_image + 1
        };
        cx.notify();
    }

    fn start_imported_vlm_jobs(&mut self, pack_id: Uuid, cx: &mut Context<Self>) {
        let ids = self
            .database
            .as_ref()
            .and_then(|database| database.lock().ok())
            .and_then(|database| database.list_image_semantics(Some(pack_id)).ok())
            .map(|items| {
                items
                    .into_iter()
                    .filter(|item| {
                        item.image_type_source == "imported"
                            && matches!(item.status.as_str(), "pending" | "failed")
                    })
                    .map(|item| item.content_id)
                    .collect()
            })
            .unwrap_or_default();
        self.start_vlm_jobs(ids, cx);
    }

    fn refresh_semantic_items(&mut self, cx: &mut Context<Self>) {
        // Clear existing data and reload from the first page
        self.semantic_items.clear();
        self.semantic_offset = 0;
        self.semantic_has_more = true;
        self.semantic_loading_more = false;

        // Scroll to top
        self.semantic_scroll_handle
            .scroll_to_item(0, ScrollStrategy::Top);

        // Load first page
        self.load_more_semantic_items(cx);
    }

    fn load_more_semantic_items(&mut self, cx: &mut Context<Self>) {
        if self.semantic_loading_more || !self.semantic_has_more {
            return;
        }

        let Some(database) = self.database.clone() else {
            return;
        };

        let pack_filter = self.semantic_pack_filter;
        let review_only = self.semantic_review_only;
        let type_filter = self.semantic_type_filter;
        let status_filter = self.semantic_status_filter.clone();
        let offset = self.semantic_offset;
        let limit = LIBRARY_PAGE_SIZE;

        self.semantic_loading_more = true;
        cx.notify();

        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    database
                        .lock()
                        .map_err(|_| "数据库锁已损坏".to_owned())
                        .and_then(|db| {
                            db.list_image_semantics_page(
                                pack_filter,
                                review_only,
                                type_filter,
                                status_filter.as_deref(),
                                offset,
                                limit,
                            )
                            .map_err(|e| e.to_string())
                        })
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.semantic_loading_more = false;
                match result {
                    Ok(mut new_items) => {
                        view.semantic_has_more = new_items.len() == limit;
                        view.semantic_offset += new_items.len();
                        view.semantic_items.append(&mut new_items);
                    }
                    Err(error) => {
                        view.notice = Some(Notice::Error(error));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn edit_semantic_item(&mut self, id: Uuid, cx: &mut Context<Self>) {
        let Some(item) = self
            .semantic_items
            .iter()
            .find(|item| item.content_id == id)
        else {
            return;
        };
        self.semantic_editing = Some(id);
        self.semantic_revision_generation = self.semantic_revision_generation.wrapping_add(1);
        self.semantic_revising = false;
        self.semantic_review_input
            .update(cx, |input, cx| input.reset(cx));
        self.semantic_edit_type = item.image_type;
        let caption = item.caption.clone().unwrap_or_default();
        let tags = item.semantic_tags.join(", ");
        let ocr = item.visible_text.clone().unwrap_or_default();
        self.semantic_caption_input
            .update(cx, |input, cx| input.set_text(caption, cx));
        self.semantic_tags_input
            .update(cx, |input, cx| input.set_text(tags, cx));
        self.semantic_ocr_input
            .update(cx, |input, cx| input.set_text(ocr, cx));
        cx.notify();
    }

    fn propose_semantic_revision(&mut self, cx: &mut Context<Self>) {
        if self.semantic_revising {
            return;
        }
        let (Some(id), Some(database)) = (self.semantic_editing, self.database.clone()) else {
            return;
        };
        let config = vlm::VlmConfig::from(self.vlm_settings.clone());
        if let Err(error) = config.validate() {
            self.notice = Some(Notice::Error(error.to_string()));
            cx.notify();
            return;
        }
        let snapshot = database
            .lock()
            .map_err(|_| "数据库锁已损坏".to_owned())
            .and_then(|db| {
                let current = db.get_image_semantics(id).map_err(|e| e.to_string())?;
                let path = db.semantic_media_path(id).map_err(|e| e.to_string())?;
                Ok((current, path))
            });
        let (current, path) = match snapshot {
            Ok(value) => value,
            Err(error) => {
                self.notice = Some(Notice::Error(error));
                cx.notify();
                return;
            }
        };
        let input_snapshot = (
            self.semantic_caption_input.read(cx).text().to_owned(),
            self.semantic_tags_input.read(cx).text().to_owned(),
            self.semantic_ocr_input.read(cx).text().to_owned(),
            self.semantic_edit_type,
        );
        let instruction = self.semantic_review_input.read(cx).text().to_owned();
        self.semantic_revision_generation = self.semantic_revision_generation.wrapping_add(1);
        let generation = self.semantic_revision_generation;
        self.semantic_revising = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let analyzed = current.clone();
            let result = cx
                .background_executor()
                .spawn(async move {
                    vlm::propose_revision(&config, &path, &analyzed, &instruction)
                        .map_err(|e| e.to_string())
                })
                .await;
            let _ = this.update(cx, |view, cx| {
                if view.semantic_revision_generation != generation
                    || !view
                        .database
                        .as_ref()
                        .is_some_and(|db| Arc::ptr_eq(db, &database))
                {
                    return;
                }
                view.semantic_revising = false;
                let inputs_unchanged = input_snapshot
                    == (
                        view.semantic_caption_input.read(cx).text().to_owned(),
                        view.semantic_tags_input.read(cx).text().to_owned(),
                        view.semantic_ocr_input.read(cx).text().to_owned(),
                        view.semantic_edit_type,
                    );
                let data_unchanged = database
                    .lock()
                    .ok()
                    .and_then(|db| db.get_image_semantics(id).ok())
                    .is_some_and(|item| item == current);
                if view.semantic_editing != Some(id) || !inputs_unchanged || !data_unchanged {
                    cx.notify();
                    return;
                }
                match result {
                    Ok(proposal) => {
                        view.semantic_edit_type = match proposal.suggested_category.as_str() {
                            "sticker" => ImageType::Sticker,
                            "illustration" => ImageType::Illustration,
                            _ => current.image_type,
                        };
                        view.semantic_caption_input
                            .update(cx, |input, cx| input.set_text(proposal.caption, cx));
                        view.semantic_tags_input
                            .update(cx, |input, cx| input.set_text(proposal.tags.join(", "), cx));
                        view.semantic_ocr_input
                            .update(cx, |input, cx| input.set_text(proposal.visible_text, cx));
                        view.notice = Some(Notice::Info(format!(
                            "复审候选已生成，尚未保存。{}",
                            proposal.category_review_reason
                        )));
                    }
                    Err(error) => view.notice = Some(Notice::Error(error)),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn save_semantic_edit(&mut self, cx: &mut Context<Self>) {
        let (Some(id), Some(database)) = (self.semantic_editing, self.database.clone()) else {
            return;
        };
        let caption = self.semantic_caption_input.read(cx).text().to_owned();
        let tags = self
            .semantic_tags_input
            .read(cx)
            .text()
            .split([',', '，', '\n'])
            .map(str::trim)
            .filter(|tag| !tag.is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let ocr = self.semantic_ocr_input.read(cx).text().to_owned();
        let result = database
            .lock()
            .map_err(|_| "数据库锁已损坏".to_owned())
            .and_then(|mut database| {
                database
                    .edit_image_semantics(id, self.semantic_edit_type, &caption, &tags, &ocr)
                    .map_err(|error| error.to_string())
            });
        match result {
            Ok(()) => {
                self.semantic_editing = None;
                self.refresh_semantic_items(cx);
                self.schedule_semantic_rebuild(cx);
                self.start_refresh_library(cx);
                self.notice = Some(Notice::Success("语义内容已保存".to_owned()));
            }
            Err(error) => self.notice = Some(Notice::Error(error)),
        }
        cx.notify();
    }

    fn batch_resolve_semantic_items(&mut self, image_type: ImageType, cx: &mut Context<Self>) {
        if self.semantic_selected_items.is_empty() {
            self.notice = Some(Notice::Error("未选择任何项目".to_owned()));
            cx.notify();
            return;
        }

        let Some(database) = self.database.clone() else {
            return;
        };

        let selected_ids: Vec<Uuid> = self.semantic_selected_items.iter().copied().collect();
        let count = selected_ids.len();

        let result = database
            .lock()
            .map_err(|_| "数据库锁已损坏".to_owned())
            .and_then(|mut database| {
                for id in selected_ids {
                    database
                        .resolve_image_review(id, image_type)
                        .map_err(|e| e.to_string())?;
                }
                Ok(())
            });

        match result {
            Ok(()) => {
                self.semantic_selected_items.clear();
                self.refresh_semantic_items(cx);
                self.schedule_semantic_rebuild(cx);
                self.notice = Some(Notice::Success(format!("已批量标记 {} 个项目", count)));
            }
            Err(error) => {
                self.notice = Some(Notice::Error(error));
            }
        }
        cx.notify();
    }

    fn schedule_semantic_rebuild(&mut self, cx: &mut Context<Self>) {
        // Mark that a rebuild is pending
        self.semantic_rebuild_pending = true;

        // Schedule the actual rebuild after a 2-second delay
        cx.spawn(async move |this, cx| {
            // Wait 2 seconds
            cx.background_executor()
                .timer(std::time::Duration::from_secs(2))
                .await;

            // Check if rebuild is still pending
            let should_rebuild = this
                .update(cx, |view, _| {
                    let pending = view.semantic_rebuild_pending;
                    view.semantic_rebuild_pending = false;
                    pending
                })
                .unwrap_or(false);

            if should_rebuild {
                let _ = this.update(cx, |view, cx| {
                    view.start_semantic_rebuild(cx);
                });
            }
        })
        .detach();
    }

    fn start_semantic_rebuild(&mut self, cx: &mut Context<Self>) {
        let Some(database) = self.database.clone() else {
            return;
        };
        cx.spawn(async move |this, cx| {
            let completed_database = database.clone();
            let scan_database = database.clone();
            let ids = cx
                .background_executor()
                .spawn(async move {
                    scan_database
                        .lock()
                        .map_err(|_| "数据库锁已损坏".to_owned())
                        .and_then(|database| {
                            database
                                .list_stale_semantic_indexes()
                                .map_err(|error| error.to_string())
                        })
                })
                .await;
            let mut errors = Vec::new();
            match ids {
                Ok(ids) => {
                    for id in ids {
                        let worker_database = database.clone();
                        let result = cx
                            .background_executor()
                            .spawn(async move {
                                worker_database
                                    .lock()
                                    .map_err(|_| "数据库锁已损坏".to_owned())
                                    .and_then(|mut database| {
                                        database
                                            .rebuild_image_semantics(id)
                                            .map_err(|error| error.to_string())
                                    })
                            })
                            .await;
                        if let Err(error) = result {
                            errors.push(error);
                        }
                        let still_active = this
                            .update(cx, |view, cx| {
                                if !view.database.as_ref().is_some_and(|database| {
                                    Arc::ptr_eq(database, &completed_database)
                                }) {
                                    return false;
                                }
                                view.refresh_semantic_items(cx);
                                cx.notify();
                                true
                            })
                            .unwrap_or(false);
                        if !still_active {
                            return;
                        }
                    }
                }
                Err(error) => errors.push(error),
            }
            let _ = this.update(cx, |view, cx| {
                if !view
                    .database
                    .as_ref()
                    .is_some_and(|database| Arc::ptr_eq(database, &completed_database))
                {
                    return;
                }
                if !errors.is_empty() {
                    view.notice = Some(Notice::Error(format!(
                        "语义索引构建失败：{}",
                        errors.join("; ")
                    )));
                }
                view.refresh_semantic_items(cx);
                cx.notify();
            });
        })
        .detach();
    }

    fn render_semantics_page(&self, cx: &mut Context<Self>) -> AnyElement {
        // No need for in-memory filtering - database already filtered the data
        let item_count = self.semantic_items.len();
        let row_count = item_count;

        div()
            .size_full()
            .flex()
            .flex_col()
            .gap_3()
            .px_8()
            .pb_6()
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .child(
                        glass_pill("semantic-review-filter")
                            .child(if self.semantic_review_only {
                                "待审核"
                            } else {
                                "全部图片"
                            })
                            .on_click(cx.listener(|view, _, _, cx| {
                                view.semantic_review_only = !view.semantic_review_only;
                                view.refresh_semantic_items(cx);
                            })),
                    )
                    .child(
                        glass_pill("semantic-type-filter")
                            .child(match self.semantic_type_filter {
                                None => "全部类型",
                                Some(ImageType::Sticker) => "仅Sticker",
                                Some(ImageType::Illustration) => "仅插画",
                                Some(ImageType::Unknown) => "仅未知",
                            })
                            .on_click(cx.listener(|view, _, _, cx| {
                                view.semantic_type_filter = match view.semantic_type_filter {
                                    None => Some(ImageType::Sticker),
                                    Some(ImageType::Sticker) => Some(ImageType::Illustration),
                                    Some(ImageType::Illustration) => Some(ImageType::Unknown),
                                    Some(ImageType::Unknown) => None,
                                };
                                view.refresh_semantic_items(cx);
                            })),
                    )
                    .child(
                        glass_pill("semantic-status-filter")
                            .child(match self.semantic_status_filter.as_deref() {
                                None => "全部状态",
                                Some("pending") => "待处理",
                                Some("done") => "已完成",
                                Some("failed") => "失败",
                                _ => "全部状态",
                            })
                            .on_click(cx.listener(|view, _, _, cx| {
                                view.semantic_status_filter =
                                    match view.semantic_status_filter.as_deref() {
                                        None => Some("pending".to_owned()),
                                        Some("pending") => Some("done".to_owned()),
                                        Some("done") => Some("failed".to_owned()),
                                        Some("failed") => None,
                                        _ => None,
                                    };
                                view.refresh_semantic_items(cx);
                            })),
                    )
                    .child(
                        glass_pill("semantic-refresh")
                            .child("刷新")
                            .on_click(cx.listener(|view, _, _, cx| {
                                view.refresh_semantic_items(cx);
                                cx.notify();
                            })),
                    )
                    .child(
                        glass_pill("semantic-retry-pack")
                            .child(if self.semantic_jobs_running {
                                format!(
                                    "处理中 {}/{}",
                                    self.semantic_job_progress.0, self.semantic_job_progress.1
                                )
                            } else {
                                "处理当前资源包".to_owned()
                            })
                            .when(!self.semantic_jobs_running, |button| {
                                button.on_click(cx.listener(|view, _, _, cx| {
                                    let ids = view
                                        .semantic_items
                                        .iter()
                                        .map(|item| item.content_id)
                                        .collect();
                                    view.start_vlm_jobs(ids, cx);
                                    cx.notify();
                                }))
                            }),
                    )
                    .child(
                        glass_pill("semantic-rebuild")
                            .child("重建失效索引")
                            .on_click(
                                cx.listener(|view, _, _, cx| view.start_semantic_rebuild(cx)),
                            ),
                    )
                    .when(!self.semantic_selected_items.is_empty(), |div| {
                        div.child(
                            glass_pill("semantic-batch-clear")
                                .child(format!("取消选择 ({})", self.semantic_selected_items.len()))
                                .on_click(cx.listener(|view, _, _, cx| {
                                    view.semantic_selected_items.clear();
                                    cx.notify();
                                })),
                        )
                        .child(
                            glass_pill("semantic-batch-sticker")
                                .child("批量→Sticker")
                                .bg(rgb(ACCENT))
                                .text_color(rgb(0xffffff))
                                .on_click(cx.listener(|view, _, _, cx| {
                                    view.batch_resolve_semantic_items(ImageType::Sticker, cx);
                                })),
                        )
                        .child(
                            glass_pill("semantic-batch-illustration")
                                .child("批量→插画")
                                .bg(rgb(ACCENT))
                                .text_color(rgb(0xffffff))
                                .on_click(cx.listener(|view, _, _, cx| {
                                    view.batch_resolve_semantic_items(ImageType::Illustration, cx);
                                })),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .child(
                        glass_pill("semantic-all-packs")
                            .child("全部资源包")
                            .on_click(cx.listener(|view, _, _, cx| {
                                view.semantic_pack_filter = None;
                                view.refresh_semantic_items(cx);
                                cx.notify();
                            })),
                    )
                    .children(self.meme_packs.iter().map(|pack| {
                        let id = pack.id;
                        glass_pill(SharedString::from(format!("semantic-pack-{id}")))
                            .child(pack.name.clone())
                            .when(self.semantic_pack_filter == Some(id), |button| {
                                button.bg(rgb(ACCENT)).text_color(rgb(0xffffff))
                            })
                            .on_click(cx.listener(move |view, _, _, cx| {
                                view.semantic_pack_filter = Some(id);
                                view.refresh_semantic_items(cx);
                                cx.notify();
                            }))
                    })),
            )
            .child(
                uniform_list(
                    "semantic-review-list",
                    row_count,
                    cx.processor(move |view, range: std::ops::Range<usize>, _, cx| {
                        // Load more when approaching bottom
                        if range.end + 2 >= row_count && !view.semantic_loading_more {
                            view.load_more_semantic_items(cx);
                        }

                        // Render visible items
                        range
                            .filter_map(|row_ix| {
                                let item = view.semantic_items.get(row_ix)?;
                                Some(view.render_semantic_item(item, cx))
                            })
                            .collect()
                    }),
                )
                .with_sizing_behavior(ListSizingBehavior::Infer)
                .track_scroll(self.semantic_scroll_handle.clone()),
            )
            .into_any_element()
    }

    fn render_semantic_item(
        &self,
        item: &memelith_core::ImageSemantics,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let id = item.content_id;
        let is_editing = self.semantic_editing == Some(id);
        let is_selected = self.semantic_selected_items.contains(&id);

        let mut container = div()
            .id(SharedString::from(format!("semantic-item-{id}")))
            .flex()
            .flex_col()
            .py_3()
            .border_b_1()
            .border_color(rgba(LABEL_3))
            .when(is_selected, |div| div.bg(rgba(0x3B6DFF10)));

        // Main content row (checkbox + image + info)
        let mut row = div().flex().gap_4();

        // Checkbox for batch selection
        let checkbox_id_elem = ElementId::Name(format!("semantic-checkbox-{}", id).into());
        let checkbox_id = id.clone();
        row = row.child(
            div()
                .id(checkbox_id_elem)
                .w(px(24.))
                .h(px(24.))
                .flex()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .size(px(18.))
                        .border_1()
                        .border_color(rgba(LABEL_2))
                        .rounded(px(4.))
                        .when(is_selected, |inner| {
                            inner
                                .bg(rgb(ACCENT))
                                .border_color(rgb(ACCENT))
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_xs()
                                .text_color(rgb(0xffffff))
                                .child("✓")
                        }),
                )
                .on_click(cx.listener(move |view, _, _, cx| {
                    if view.semantic_selected_items.contains(&checkbox_id) {
                        view.semantic_selected_items.remove(&checkbox_id);
                    } else {
                        view.semantic_selected_items.insert(checkbox_id);
                    }
                    cx.notify();
                })),
        );

        if let Some(root) = &self.storage_root {
            row = row.child(
                img(root.join(&item.relative_path))
                    .w(px(128.))
                    .h(px(128.))
                    .object_fit(ObjectFit::Contain),
            );
        }

        row = row.child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap_2()
                .child(div().text_sm().child(format!(
                    "{} · {} · 索引 {}",
                    item.relative_path.display(),
                    item.status,
                    item.embedding_status
                )))
                .child(
                    div()
                        .text_sm()
                        .child(item.caption.clone().unwrap_or_default()),
                )
                .child(
                    div()
                        .text_sm()
                        .child(item.visible_text.clone().unwrap_or_default()),
                )
                .children(item.reclassification_history.iter().rev().map(|record| {
                    div().text_xs().text_color(rgba(LABEL_2)).child(format!(
                        "{} · {} → {} · {}",
                        record.at, record.from_category, record.to_category, record.reason
                    ))
                }))
                .child(div().text_xs().text_color(rgba(LABEL_2)).child(format!(
                    "{} {} {}",
                    item.category_review_reason.as_deref().unwrap_or(""),
                    item.suggested_category.as_deref().unwrap_or(""),
                    item.embedding_error
                        .as_deref()
                        .or(item.error.as_deref())
                        .unwrap_or("")
                )))
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap_2()
                        .children(
                            [
                                (ImageType::Unknown, "未知"),
                                (ImageType::Sticker, "Sticker"),
                                (ImageType::Illustration, "插画"),
                            ]
                            .into_iter()
                            .enumerate()
                            .map(|(index, (kind, label))| {
                                glass_pill(SharedString::from(format!(
                                    "semantic-type-{id}-{index}"
                                )))
                                .child(label)
                                .when(item.image_type == kind, |button| {
                                    button.bg(rgb(ACCENT)).text_color(rgb(0xffffff))
                                })
                                .when(!is_editing, |button| {
                                    button.on_click(cx.listener(move |view, _, _, cx| {
                                        if let Some(database) = view.database.clone() {
                                            let result = database
                                                .lock()
                                                .map_err(|_| "数据库锁已损坏".to_owned())
                                                .and_then(|mut database| {
                                                    database
                                                        .resolve_image_review(id, kind)
                                                        .map_err(|e| e.to_string())
                                                });
                                            if let Err(error) = result {
                                                view.notice = Some(Notice::Error(error));
                                            }
                                            view.refresh_semantic_items(cx);
                                            view.schedule_semantic_rebuild(cx);
                                            cx.notify();
                                        }
                                    }))
                                })
                            }),
                        )
                        .child(
                            glass_pill(SharedString::from(format!("semantic-edit-{id}")))
                                .child(if is_editing { "取消编辑" } else { "编辑" })
                                .on_click(cx.listener(move |view, _, _, cx| {
                                    if view.semantic_editing == Some(id) {
                                        view.semantic_editing = None;
                                    } else {
                                        view.edit_semantic_item(id, cx);
                                    }
                                    cx.notify();
                                })),
                        )
                        .child(
                            glass_pill(SharedString::from(format!("semantic-retry-{id}")))
                                .child("重试")
                                .on_click(cx.listener(move |view, _, _, cx| {
                                    view.start_vlm_jobs(vec![id], cx);
                                    cx.notify();
                                })),
                        ),
                ),
        );

        container = container.child(row);

        // Inline edit form when editing this item
        if is_editing {
            container = container.child(
                div()
                    .mt_4()
                    .pl(px(128. + 16.)) // Align with text content
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(div().text_xs().text_color(rgba(LABEL_2)).child("Caption"))
                            .child(self.semantic_caption_input.clone()),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(div().text_xs().text_color(rgba(LABEL_2)).child("Tags"))
                            .child(self.semantic_tags_input.clone()),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(div().text_xs().text_color(rgba(LABEL_2)).child("OCR Text"))
                            .child(self.semantic_ocr_input.clone()),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(div().text_xs().text_color(rgba(LABEL_2)).child("图片类型"))
                            .child(
                                div().flex().gap_2().children(
                                    [
                                        (ImageType::Unknown, "未知"),
                                        (ImageType::Sticker, "Sticker"),
                                        (ImageType::Illustration, "插画"),
                                    ]
                                    .into_iter()
                                    .enumerate()
                                    .map(
                                        |(index, (kind, label))| {
                                            glass_pill(("semantic-edit-type", index))
                                                .child(label)
                                                .when(self.semantic_edit_type == kind, |button| {
                                                    button.bg(rgb(ACCENT)).text_color(rgb(0xffffff))
                                                })
                                                .on_click(cx.listener(move |view, _, _, cx| {
                                                    view.semantic_edit_type = kind;
                                                    cx.notify();
                                                }))
                                        },
                                    ),
                                ),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(div().text_xs().text_color(rgba(LABEL_2)).child("审查备注"))
                            .child(self.semantic_review_input.clone()),
                    )
                    .child(
                        div()
                            .flex()
                            .gap_2()
                            .child(
                                glass_pill("semantic-propose-revision")
                                    .child(if self.semantic_revising {
                                        "复审中"
                                    } else {
                                        "重新分析"
                                    })
                                    .when(!self.semantic_revising, |button| {
                                        button.on_click(cx.listener(|view, _, _, cx| {
                                            view.propose_semantic_revision(cx)
                                        }))
                                    }),
                            )
                            .child(primary_pill("semantic-save-edit").child("保存").on_click(
                                cx.listener(|view, _, _, cx| view.save_semantic_edit(cx)),
                            )),
                    ),
            );
        }

        container.into_any_element()
    }

    fn start_vlm_jobs(&mut self, content_ids: Vec<Uuid>, cx: &mut Context<Self>) {
        if self.semantic_jobs_running {
            self.semantic_job_queue.extend(content_ids);
            return;
        }
        if content_ids.is_empty() {
            return;
        }
        if vlm::VlmConfig::from(self.vlm_settings.clone())
            .validate()
            .is_err()
        {
            self.notice = Some(Notice::Info("请先在设置中配置 VLM".to_owned()));
            return;
        }
        let Some(database) = self.database.clone() else {
            return;
        };
        self.semantic_jobs_running = true;
        self.semantic_job_progress = (0, content_ids.len());
        let completed_database = database.clone();
        cx.spawn(async move |this, cx| {
            let mut errors = Vec::new();
            for (index, content_id) in content_ids.into_iter().enumerate() {
                let database = database.clone();
                let config = match this.update(cx, |view, _| {
                    vlm::VlmConfig::from(view.vlm_settings.clone())
                }) {
                    Ok(config) => config,
                    Err(_) => return,
                };
                let result = cx
                    .background_executor()
                    .spawn(async move {
                        let path = database
                            .lock()
                            .map_err(|_| "数据库锁已损坏".to_owned())
                            .and_then(|mut database| {
                                let semantics = database
                                    .get_image_semantics(content_id)
                                    .map_err(|error| error.to_string())?;
                                if semantics.status == "done" {
                                    database
                                        .rebuild_image_semantics(content_id)
                                        .map_err(|error| error.to_string())?;
                                    return Ok(None);
                                }
                                database
                                    .semantic_media_path(content_id)
                                    .map(Some)
                                    .map_err(|error| error.to_string())
                            });
                        path.and_then(|path| {
                            let Some(path) = path else {
                                return Ok(());
                            };
                            vlm::analyze_and_persist(
                                database.clone(),
                                config.clone(),
                                content_id,
                                &path,
                            )
                        })
                    })
                    .await;
                if let Err(error) = result {
                    errors.push(error);
                }
                let still_active = this
                    .update(cx, |view, cx| {
                        if !view
                            .database
                            .as_ref()
                            .is_some_and(|database| Arc::ptr_eq(database, &completed_database))
                        {
                            return false;
                        }
                        view.semantic_job_progress.0 = index + 1;
                        view.refresh_semantic_items(cx);
                        cx.notify();
                        true
                    })
                    .unwrap_or(false);
                if !still_active {
                    return;
                }
            }
            let _ = this.update(cx, |view, cx| {
                if !view
                    .database
                    .as_ref()
                    .is_some_and(|database| Arc::ptr_eq(database, &completed_database))
                {
                    return;
                }
                view.semantic_jobs_running = false;
                if let Err(error) = view.refresh_library() {
                    view.notice = Some(Notice::Error(format!("语义任务完成，但刷新失败：{error}")));
                } else if let Some(error) = errors.first() {
                    view.notice = Some(Notice::Error(format!(
                        "{} 张图片语义处理失败：{error}",
                        errors.len()
                    )));
                }
                view.refresh_semantic_items(cx);
                let queued = std::mem::take(&mut view.semantic_job_queue);
                if !queued.is_empty() {
                    view.start_vlm_jobs(queued, cx);
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn save_meme(&mut self, _: &gpui::ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.analyzing_images || self.detecting_characters || self.collecting {
            self.notice = Some(Notice::Info("图片处理完成后才能保存 Meme".to_owned()));
            cx.notify();
            return;
        }
        if self.draft_contents.is_empty() {
            self.notice = Some(Notice::Error("请至少添加一张图片或一段文字".to_owned()));
            cx.notify();
            return;
        }
        let Some(inbox_id) = self.inbox_id else {
            self.notice = Some(Notice::Error("Inbox 尚未准备好".to_owned()));
            cx.notify();
            return;
        };
        let name = optional_input_text(&self.name_input.read(cx).text());
        let description = optional_input_text(&self.description_input.read(cx).text());
        let tags = match parse_tag_input(&self.tags_input.read(cx).text()) {
            Ok(tags) => tags,
            Err(invalid_tags) => {
                self.notice = Some(Notice::Error(format!(
                    "Tag 必须使用 key:value 格式：{}",
                    invalid_tags.join("、")
                )));
                cx.notify();
                return;
            }
        };
        let collector_ids = self
            .draft_contents
            .iter()
            .filter_map(DraftContent::collector_item_id)
            .collect::<Vec<_>>();
        let collector_draft = !collector_ids.is_empty();
        if collector_draft && collector_ids.len() != self.draft_contents.len() {
            self.notice = Some(Notice::Error(
                "Collector 内容与普通草稿不能混合保存".to_owned(),
            ));
            cx.notify();
            return;
        }

        let Some(database) = self.database.clone() else {
            self.notice = Some(Notice::Error("数据库尚未打开".to_owned()));
            cx.notify();
            return;
        };
        let mut database = match database.lock() {
            Ok(database) => database,
            Err(_) => {
                self.notice = Some(Notice::Error("数据库锁已损坏".to_owned()));
                cx.notify();
                return;
            }
        };
        let (result, tags_to_attach) = if collector_draft {
            (
                database.promote_collector_items(
                    inbox_id,
                    collector_ids,
                    NewMemeFromCollector {
                        name,
                        description,
                        tags,
                    },
                ),
                Vec::new(),
            )
        } else {
            let contents = self
                .draft_contents
                .iter()
                .map(|content| match content {
                    DraftContent::Image { path, .. } => NewMemeContent::Image {
                        source_path: path.clone(),
                    },
                    DraftContent::Text { text, .. } => NewMemeContent::Text { text: text.clone() },
                    DraftContent::Motion { .. } => {
                        unreachable!("motion drafts always originate from Collector")
                    }
                })
                .collect();
            (
                database.create_meme(
                    inbox_id,
                    NewMeme {
                        name,
                        description,
                        contents,
                    },
                ),
                tags,
            )
        };
        let meme = match result {
            Ok(meme) => meme,
            Err(error) => {
                drop(database);
                let message = if matches!(&error, memelith_core::Error::DuplicateCollectorItem(_)) {
                    match self.refresh_library() {
                        Ok(()) => format!("保存失败：{error}；Collector 重复状态已刷新"),
                        Err(refresh_error) => {
                            format!("保存失败：{error}；刷新 Collector 失败：{refresh_error}")
                        }
                    }
                } else {
                    format!("保存失败：{error}")
                };
                self.notice = Some(Notice::Error(message));
                cx.notify();
                return;
            }
        };

        let type_selections = self
            .draft_contents
            .iter()
            .zip(&meme.contents)
            .filter_map(|(draft, content)| {
                draft
                    .manual_type()
                    .map(|image_type| (content.id(), image_type))
            })
            .collect::<Vec<_>>();
        let type_error = database.set_manual_image_types(&type_selections).err();
        let semantic_content_ids = meme
            .contents
            .iter()
            .filter_map(|content| match content {
                MemeContent::Image(image) => Some(image.id),
                MemeContent::Motion(motion) => Some(motion.id),
                _ => None,
            })
            .collect();
        let mut tag_error = None;
        for tag_name in tags_to_attach {
            let tag = match database.list_tags().and_then(|known| {
                if let Some(tag) = known
                    .into_iter()
                    .find(|tag| tag.name.eq_ignore_ascii_case(&tag_name))
                {
                    Ok(tag)
                } else {
                    database.create_tag(NewTag { name: tag_name })
                }
            }) {
                Ok(tag) => tag,
                Err(error) => {
                    tag_error = Some(error.to_string());
                    break;
                }
            };
            if let Err(error) = database.attach_tag_to_meme(meme.id, tag.id) {
                tag_error = Some(error.to_string());
                break;
            }
        }

        drop(database);
        self.start_vlm_jobs(semantic_content_ids, cx);
        self.reset_add_form(cx);
        if let Err(error) = self.refresh_library() {
            self.notice = Some(Notice::Error(format!(
                "Meme 已保存，但刷新列表失败：{error}"
            )));
        } else if let Some(error) = type_error {
            self.notice = Some(Notice::Error(format!(
                "Meme 已保存，但图片类型保存失败：{error}"
            )));
            self.page = Page::All;
        } else if let Some(error) = tag_error {
            self.notice = Some(Notice::Error(format!(
                "Meme 已保存，但部分 Tag 未关联：{error}"
            )));
            self.page = Page::All;
        } else {
            self.notice = Some(Notice::Success("Meme 已保存到 Inbox".to_owned()));
            self.page = Page::All;
        }
        cx.notify();
    }

    fn reset_add_form(&mut self, cx: &mut Context<Self>) {
        self.draft_contents.clear();
        self.active_draft_image = 0;
        self.composing_text = false;
        for input in [
            &self.name_input,
            &self.description_input,
            &self.tags_input,
            &self.text_content_input,
        ] {
            input.update(cx, |input, cx| input.reset(cx));
        }
    }

    fn draft_uses_collector(&self) -> bool {
        self.draft_contents
            .iter()
            .any(|content| content.collector_item_id().is_some())
    }

    fn refresh_library(&mut self) -> Result<(), memelith_core::Error> {
        let database = self.database.clone().ok_or_else(|| {
            memelith_core::Error::InvalidDatabase("database is not open".to_owned())
        })?;
        let snapshot = load_library_snapshot(&database, true)?;
        self.apply_library_snapshot(snapshot);
        Ok(())
    }

    fn start_refresh_library(&mut self, cx: &mut Context<Self>) {
        let Some(database) = self.database.clone() else {
            return;
        };
        self.refresh_generation = self.refresh_generation.wrapping_add(1);
        let generation = self.refresh_generation;
        let completed_database = database.clone();
        self.refreshing = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { load_library_snapshot(&database, false) })
                .await;
            let _ = this.update(cx, |view, cx| {
                if view.refresh_generation != generation
                    || !view
                        .database
                        .as_ref()
                        .is_some_and(|database| Arc::ptr_eq(database, &completed_database))
                {
                    return;
                }
                view.refreshing = false;
                match result {
                    Ok(snapshot) => {
                        view.apply_library_snapshot(snapshot);
                        if !view.meme_search_input.read(cx).text().trim().is_empty() {
                            view.start_full_meme_load(cx);
                        }
                    }
                    Err(error) => {
                        view.notice = Some(Notice::Error(format!("无法刷新 Meme：{error}")));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn apply_library_snapshot(&mut self, snapshot: LibrarySnapshot) {
        self.refresh_generation = self.refresh_generation.wrapping_add(1);
        self.pack_names = snapshot.pack_names;
        self.meme_packs = snapshot.meme_packs;
        self.memes = snapshot.memes;
        self.meme_tags = snapshot.meme_tags;
        self.tags = snapshot.tags;
        self.apply_collector_items(snapshot.collector_items);
        self.all_offset = self.memes.len();
        self.all_has_more = snapshot.memes_has_more;
        self.all_loading_more = false;
        self.collector_offset = self.collector_items.len();
        self.collector_has_more = snapshot.collector_has_more;
        self.collector_loading_more = false;
    }

    fn load_more_memes(&mut self, cx: &mut Context<Self>) {
        if self.all_loading_more || !self.all_has_more {
            return;
        }
        let Some(database) = self.database.clone() else {
            return;
        };
        let offset = self.all_offset;
        let generation = self.refresh_generation;
        let completed_database = database.clone();
        self.all_loading_more = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    let database = database.lock().map_err(|_| {
                        memelith_core::Error::InvalidDatabase("database lock poisoned".to_owned())
                    })?;
                    database.list_all_memes_page(offset, LIBRARY_PAGE_SIZE)
                })
                .await;
            let _ = this.update(cx, |view, cx| {
                if generation != view.refresh_generation
                    || !view
                        .database
                        .as_ref()
                        .is_some_and(|database| Arc::ptr_eq(database, &completed_database))
                {
                    return;
                }
                view.all_loading_more = false;
                match result {
                    Ok(mut memes) => {
                        view.all_has_more = memes.len() == LIBRARY_PAGE_SIZE;
                        view.all_offset += memes.len();
                        view.memes.append(&mut memes);
                        if !view.meme_search_input.read(cx).text().trim().is_empty() {
                            view.start_full_meme_load(cx);
                        }
                    }
                    Err(error) => {
                        view.notice = Some(Notice::Error(format!("无法加载更多 Meme：{error}")))
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn start_full_meme_load(&mut self, cx: &mut Context<Self>) {
        if self.all_loading_more || !self.all_has_more {
            return;
        }
        let Some(database) = self.database.clone() else {
            return;
        };
        self.all_loading_more = true;
        let start_offset = self.all_offset;
        let generation = self.refresh_generation;
        let completed_database = database.clone();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { load_remaining_memes(&database, start_offset) })
                .await;
            let _ = this.update(cx, |view, cx| {
                if generation != view.refresh_generation
                    || !view
                        .database
                        .as_ref()
                        .is_some_and(|database| Arc::ptr_eq(database, &completed_database))
                {
                    return;
                }
                view.all_loading_more = false;
                match result {
                    Ok(mut memes) => {
                        view.all_has_more = false;
                        view.all_offset += memes.len();
                        view.memes.append(&mut memes);
                    }
                    Err(error) => {
                        view.notice = Some(Notice::Error(format!("无法加载全部 Meme：{error}")))
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn load_more_collector_items(&mut self, cx: &mut Context<Self>) {
        if self.collector_loading_more || !self.collector_has_more {
            return;
        }
        let Some(database) = self.database.clone() else {
            return;
        };
        let offset = self.collector_offset;
        self.collector_loading_more = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    let database = database.lock().map_err(|_| {
                        memelith_core::Error::InvalidDatabase("database lock poisoned".to_owned())
                    })?;
                    database.list_collector_items_page(offset, LIBRARY_PAGE_SIZE)
                })
                .await;
            let _ = this.update(cx, |view, cx| {
                view.collector_loading_more = false;
                match result {
                    Ok(mut items) => {
                        view.collector_has_more = items.len() == LIBRARY_PAGE_SIZE;
                        view.collector_offset += items.len();
                        view.collector_items.append(&mut items);
                    }
                    Err(error) => {
                        view.notice = Some(Notice::Error(format!(
                            "无法加载更多 Collector 内容：{error}"
                        )))
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn refresh_collector(&mut self) -> Result<(), memelith_core::Error> {
        let database = self.database.clone().ok_or_else(|| {
            memelith_core::Error::InvalidDatabase("database is not open".to_owned())
        })?;
        let database = database.lock().map_err(|_| {
            memelith_core::Error::InvalidDatabase("database lock poisoned".to_owned())
        })?;
        let collector_items = database.list_collector_items()?;
        drop(database);
        self.apply_collector_items(collector_items);
        Ok(())
    }

    fn apply_collector_items(&mut self, collector_items: Vec<CollectorItem>) {
        self.collector_items = collector_items;
        self.collector_refresh_pending = false;
        let selectable_ids = self
            .collector_items
            .iter()
            .filter(|item| item.duplicate.is_none())
            .map(|item| item.id)
            .collect::<HashSet<_>>();
        self.selected_collector_items
            .retain(|id| selectable_ids.contains(id));
    }

    fn navigate(&mut self, page: Page, cx: &mut Context<Self>) {
        self.page = page;
        if page == Page::Semantics {
            self.refresh_semantic_items(cx);
        }
        if matches!(page, Page::Collector | Page::All | Page::MemePacks)
            && !self.analyzing_images
            && !self.collecting
        {
            self.start_refresh_library(cx);
        }
        cx.notify();
    }

    fn show_meme_pack(&mut self, pack_name: &str, cx: &mut Context<Self>) {
        let escaped_name = pack_name.replace('\\', "\\\\").replace('"', "\\\"");
        let query = format!("pack:\"={escaped_name}\"");
        self.meme_search_input
            .update(cx, |input, cx| input.set_text(query, cx));
        self.navigate(Page::All, cx);
    }

    fn check_sticker_pack_update(&mut self, pack_id: Uuid, cx: &mut Context<Self>) {
        if self.telegram_sticker_syncing.contains(&pack_id) {
            return;
        }
        let Some(pack) = self.meme_packs.iter().find(|pack| pack.id == pack_id) else {
            self.notice = Some(Notice::Error("MemePack 已不存在".to_owned()));
            cx.notify();
            return;
        };
        let Some(source) = pack.source.clone() else {
            self.notice = Some(Notice::Error("该 MemePack 没有 Telegram 来源".to_owned()));
            cx.notify();
            return;
        };
        if !telegram::is_sticker_pack_source(&source) {
            self.notice = Some(Notice::Error("该来源不是 Telegram 贴纸包链接".to_owned()));
            cx.notify();
            return;
        }
        let Some(runtime) = self.telegram_runtime.as_ref() else {
            self.notice = Some(Notice::Error(
                "请先在设置中启用并启动 Telegram Bot".to_owned(),
            ));
            cx.notify();
            return;
        };
        match runtime.sync_sticker_pack(pack_id, source) {
            Ok(()) => {
                self.telegram_sticker_syncing.insert(pack_id);
                self.notice = Some(Notice::Info("正在检查贴纸包更新".to_owned()));
            }
            Err(error) => {
                self.notice = Some(Notice::Error(format!("无法检查贴纸包更新：{error}")));
            }
        }
        cx.notify();
    }

    fn focus_next(&mut self, _: &FocusNext, window: &mut Window, _: &mut Context<Self>) {
        window.focus_next();
    }

    fn focus_previous(&mut self, _: &FocusPrevious, window: &mut Window, _: &mut Context<Self>) {
        window.focus_prev();
    }

    fn render_model_setup(&self, cx: &mut Context<Self>) -> AnyElement {
        let (title, detail, progress, progress_label) = match &self.model_setup_state {
            ModelSetupState::Checking => (
                "正在准备本地模型".to_owned(),
                "正在检查已下载文件；首次运行需要下载约 992 MiB。".to_owned(),
                None,
                None,
            ),
            ModelSetupState::Downloading(progress) => {
                let action = match progress.phase {
                    model_download::ModelInstallPhase::Checking => "正在校验",
                    model_download::ModelInstallPhase::Downloading => "正在下载",
                };
                (
                    "正在准备本地模型".to_owned(),
                    format!("{action} {}", progress.asset_label),
                    Some(progress.fraction()),
                    Some(format!(
                        "{} / {}",
                        format_download_bytes(progress.completed_bytes),
                        format_download_bytes(progress.total_bytes)
                    )),
                )
            }
            ModelSetupState::Failed(error) => {
                ("模型下载失败".to_owned(), error.clone(), None, None)
            }
            ModelSetupState::Ready => (
                "模型已准备完成".to_owned(),
                "正在打开资料库。".to_owned(),
                Some(1.0),
                None,
            ),
        };
        let failed = matches!(self.model_setup_state, ModelSetupState::Failed(_));

        div()
            .id("model-setup-root")
            .size_full()
            .bg(rgba(CONTENT_BG))
            .text_color(rgb(INK))
            .flex()
            .flex_col()
            .child(
                div()
                    .h(px(52.))
                    .flex_none()
                    .window_control_area(WindowControlArea::Drag),
            )
            .child(
                div().flex_1().flex().items_center().justify_center().child(
                    div()
                        .w(px(520.))
                        .flex()
                        .flex_col()
                        .items_start()
                        .gap_4()
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .text_color(rgb(ACCENT))
                                .child(APPLICATION_NAME.to_uppercase()),
                        )
                        .child(
                            div()
                                .text_size(px(28.))
                                .font_weight(FontWeight::BOLD)
                                .child(title),
                        )
                        .child(
                            div()
                                .w_full()
                                .text_sm()
                                .line_height(px(22.))
                                .text_color(if failed { rgb(DANGER) } else { rgba(LABEL_2) })
                                .child(detail),
                        )
                        .when_some(progress, |element, fraction| {
                            element.child(
                                div()
                                    .w_full()
                                    .h(px(6.))
                                    .rounded_full()
                                    .overflow_hidden()
                                    .bg(rgba(0x3c3c4314))
                                    .child(
                                        div()
                                            .h_full()
                                            .w(relative(fraction))
                                            .rounded_full()
                                            .bg(rgb(ACCENT)),
                                    ),
                            )
                        })
                        .when_some(progress_label, |element, label| {
                            element.child(
                                div()
                                    .w_full()
                                    .text_xs()
                                    .text_color(rgba(LABEL_3))
                                    .child(label),
                            )
                        })
                        .when(failed, |element| {
                            element.child(
                                primary_pill("retry-model-setup")
                                    .on_click(cx.listener(Self::retry_model_setup))
                                    .child("重试下载"),
                            )
                        }),
                ),
            )
            .into_any_element()
    }

    fn render_onboarding(&self, cx: &mut Context<Self>) -> AnyElement {
        let button_label = if self.opening_storage.is_some() {
            "正在打开…"
        } else {
            "选择存储位置"
        };
        div()
            .id("onboarding-root")
            .on_action(cx.listener(Self::focus_next))
            .on_action(cx.listener(Self::focus_previous))
            .size_full()
            .bg(rgba(CONTENT_BG))
            .text_color(rgb(INK))
            .flex()
            .flex_col()
            .child(
                div()
                    .h(px(52.))
                    .flex_none()
                    .window_control_area(WindowControlArea::Drag),
            )
            .child(
                div().flex_1().flex().items_center().justify_center().child(
                    glass_card()
                        .rounded(px(20.))
                        .w(px(540.))
                        .p_10()
                        .flex()
                        .flex_col()
                        .items_start()
                        .gap_5()
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .text_color(rgb(ACCENT))
                                .child(APPLICATION_NAME.to_uppercase()),
                        )
                        .child(
                            div()
                                .text_size(px(30.))
                                .font_weight(FontWeight::BOLD)
                                .child("先为 Meme 找一个家"),
                        )
                        .child(
                            div()
                                .text_sm()
                                .line_height(px(22.))
                                .text_color(rgba(LABEL_2))
                                .child(
                                    "数据库、图片与文字都会保存在你选择的文件夹中，之后也可以在设置里更换。",
                                ),
                        )
                        .when_some(self.notice.as_ref(), |element, notice| {
                            element.child(render_notice(notice))
                        })
                        .when_some(self.opening_storage, |element, phase| {
                            element.child(self.render_storage_open_progress(phase))
                        })
                        .child(
                            primary_pill("choose-storage-onboarding")
                                .when(self.opening_storage.is_some(), |button| {
                                    button.opacity(0.55).cursor_default()
                                })
                                .when(self.opening_storage.is_none(), |button| {
                                    button.on_click(cx.listener(Self::choose_storage))
                                })
                                .child(button_label),
                        ),
                ),
            )
            .into_any_element()
    }

    fn render_storage_open_progress(&self, phase: StorageOpenPhase) -> AnyElement {
        let fraction = phase.fraction();
        let elapsed_seconds = self
            .storage_open_started
            .map(|started| started.elapsed().as_secs())
            .unwrap_or_default();
        let elapsed = if elapsed_seconds < 60 {
            format!("{elapsed_seconds} 秒")
        } else {
            format!("{} 分 {:02} 秒", elapsed_seconds / 60, elapsed_seconds % 60)
        };
        div()
            .w_full()
            .rounded(px(12.))
            .border_1()
            .border_color(rgba(EDGE_DARK))
            .bg(rgba(0x3c3c430a))
            .p_3()
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(phase.status()),
                    )
                    .child(
                        div()
                            .flex_none()
                            .text_xs()
                            .text_color(rgba(LABEL_3))
                            .child(format!(
                                "{}% · 已用 {elapsed}",
                                (fraction * 100.).round() as u32
                            )),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .h(px(6.))
                    .rounded_full()
                    .overflow_hidden()
                    .bg(rgba(0x3c3c4314))
                    .child(
                        div()
                            .h_full()
                            .w(relative(fraction))
                            .rounded_full()
                            .bg(rgb(ACCENT)),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .text_xs()
                    .line_height(px(18.))
                    .text_color(rgba(LABEL_2))
                    .child(phase.detail()),
            )
            .into_any_element()
    }

    fn render_sidebar(&self, cx: &mut Context<Self>) -> AnyElement {
        let storage_label: SharedString = self
            .storage_root
            .as_ref()
            .and_then(|path| path.file_name())
            .map(|name| name.to_string_lossy().into_owned().into())
            .unwrap_or_else(|| "未选择".into());
        div()
            .w(px(224.))
            .h_full()
            .flex_none()
            .bg(rgba(SIDEBAR_GLASS))
            .border_r_1()
            .border_color(rgba(0x0000000d))
            .flex()
            .flex_col()
            .child(
                // 预留 macOS 红绿灯区域，同时作为窗口拖拽区
                div()
                    .h(px(56.))
                    .flex_none()
                    .window_control_area(WindowControlArea::Drag),
            )
            .child(
                div()
                    .px_5()
                    .pb_3()
                    .text_size(px(15.))
                    .font_weight(FontWeight::BOLD)
                    .window_control_area(WindowControlArea::Drag)
                    .child(APPLICATION_NAME),
            )
            .child(
                div().px_4().flex().flex_col().gap_1().children(
                    [
                        Page::Collector,
                        Page::Add,
                        Page::All,
                        Page::MemePacks,
                        Page::Semantics,
                        Page::Settings,
                    ]
                    .map(|page| {
                        let selected = self.page == page;
                        div()
                            .id(("nav", page.index()))
                            .h(px(32.))
                            .px_3()
                            .rounded(px(9.))
                            .flex()
                            .items_center()
                            .gap_3()
                            .cursor_pointer()
                            .tab_index(0)
                            .focus(|style| {
                                style
                                    .bg(rgba(GLASS_STRONG))
                                    .border_1()
                                    .border_color(rgb(ACCENT))
                            })
                            .text_size(px(13.))
                            .text_color(rgb(INK))
                            .when(selected, |style| {
                                style
                                    .bg(rgba(GLASS_STRONG))
                                    .shadow(control_shadow())
                                    .font_weight(FontWeight::SEMIBOLD)
                            })
                            .when(!selected, |style| {
                                style.hover(|style| style.bg(rgba(0xffffff73)))
                            })
                            .active(|style| style.bg(rgba(0xffffffff)))
                            .on_click(cx.listener(move |view, _, _, cx| view.navigate(page, cx)))
                            .child(
                                div()
                                    .w(px(20.))
                                    .text_center()
                                    .text_color(rgb(ACCENT))
                                    .child(page.icon()),
                            )
                            .child(page.label())
                    }),
                ),
            )
            .child(div().flex_1())
            .child(
                div()
                    .px_5()
                    .pb_4()
                    .text_xs()
                    .text_color(rgba(LABEL_3))
                    .truncate()
                    .child(storage_label),
            )
            .into_any_element()
    }

    fn render_header(&self) -> AnyElement {
        let (title, subtitle): (SharedString, SharedString) = match self.page {
            Page::Collector => (
                "Collector".into(),
                format!("快速收集 · {} 项", self.collector_items.len()).into(),
            ),
            Page::Add => (
                "添加 Meme".into(),
                if self.draft_uses_collector() {
                    "补充可选信息后保存到 Inbox".to_owned().into()
                } else {
                    "保存后会进入默认的 Inbox".to_owned().into()
                },
            ),
            Page::All => (
                "全部 Meme".into(),
                format!("共 {} 个", self.memes.len()).into(),
            ),
            Page::MemePacks => (
                "MemePack".into(),
                format!("共 {} 个", self.meme_packs.len()).into(),
            ),
            Page::Semantics => (
                "语义审核".into(),
                format!("{} 张图片", self.semantic_items.len()).into(),
            ),
            Page::Settings => (
                "设置".into(),
                "管理本地存储与 Telegram Bot".to_owned().into(),
            ),
        };
        div()
            .flex_none()
            .px_8()
            .pt_6()
            .pb_4()
            .flex()
            .flex_col()
            .gap_1()
            .window_control_area(WindowControlArea::Drag)
            .child(
                div()
                    .text_size(px(26.))
                    .font_weight(FontWeight::BOLD)
                    .child(title),
            )
            .child(div().text_sm().text_color(rgba(LABEL_2)).child(subtitle))
            .into_any_element()
    }

    fn render_collector_page(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let duplicate_count = self
            .collector_items
            .iter()
            .filter(|item| item.duplicate.is_some())
            .count();
        let visible_items = self
            .collector_items
            .iter()
            .filter(|item| !self.show_only_collector_duplicates || item.duplicate.is_some())
            .collect::<Vec<_>>();
        let editing_collector_draft = self.draft_uses_collector();
        let selected_count = if editing_collector_draft {
            self.draft_contents.len()
        } else {
            self.selected_collector_items.len()
        };
        let processing = self.collecting || self.analyzing_images || self.detecting_characters;
        let available_width = (window.viewport_size().width / px(1.)) - 300.;
        let columns = (available_width / 226.).floor().max(1.) as usize;
        let row_count = visible_items.len().div_ceil(columns);
        let visible_item_ids = visible_items.iter().map(|item| item.id).collect::<Vec<_>>();
        let collector_scroll_handle = self.collector_scroll_handle.clone();

        div()
            .size_full()
            .flex()
            .flex_col()
            .child(
                div()
                    .flex_none()
                    .px_8()
                    .pb_4()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .child(
                        glass_group().child(
                            group_row()
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .child(self.collector_text_input.clone()),
                                )
                                .child(
                                    glass_pill("collect-text")
                                        .when(processing, |button| {
                                            button.opacity(0.45).cursor_default().tab_stop(false)
                                        })
                                        .when(!processing, |button| {
                                            button
                                                .on_click(cx.listener(Self::collect_collector_text))
                                        })
                                        .child("收集文字"),
                                )
                                .child(
                                    primary_pill("collect-images")
                                        .when(processing, |button| {
                                            button.opacity(0.45).cursor_default().tab_stop(false)
                                        })
                                        .when(!processing, |button| {
                                            button.on_click(
                                                cx.listener(Self::choose_collector_images),
                                            )
                                        })
                                        .child(if self.collecting {
                                            "正在收集…"
                                        } else {
                                            "选择图片"
                                        }),
                                ),
                        ),
                    )
                    .child(
                        div()
                            .h(px(32.))
                            .flex()
                            .items_center()
                            .gap_3()
                            .child(
                                div()
                                    .id("collector-duplicates-filter")
                                    .flex()
                                    .items_center()
                                    .gap_2()
                                    .cursor_pointer()
                                    .tab_index(0)
                                    .focus(|style| style.rounded(px(6.)).bg(rgba(0x007aff14)))
                                    .on_click(cx.listener(Self::toggle_collector_filter))
                                    .child(checkbox(
                                        "collector-duplicates-checkbox",
                                        self.show_only_collector_duplicates,
                                    ))
                                    .child(
                                        div().text_sm().text_color(rgb(INK)).child("只显示重复项"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgba(LABEL_3))
                                            .child(duplicate_count.to_string()),
                                    ),
                            )
                            .child(div().flex_1())
                            .child(div().text_sm().text_color(rgba(LABEL_2)).child(
                                if editing_collector_draft {
                                    format!("草稿 {selected_count} 项")
                                } else {
                                    format!("已选 {selected_count} 项")
                                },
                            ))
                            .child(
                                primary_pill("promote-collector-items")
                                    .when(
                                        selected_count == 0
                                            || processing
                                            || (self.show_only_collector_duplicates
                                                && !editing_collector_draft),
                                        |button| {
                                            button.opacity(0.45).cursor_default().tab_stop(false)
                                        },
                                    )
                                    .when(
                                        selected_count > 0
                                            && !processing
                                            && (!self.show_only_collector_duplicates
                                                || editing_collector_draft),
                                        |button| {
                                            button.on_click(
                                                cx.listener(Self::add_selected_collector_items),
                                            )
                                        },
                                    )
                                    .child(if editing_collector_draft {
                                        "查看草稿"
                                    } else {
                                        "添加"
                                    }),
                            ),
                    ),
            )
            .child(
                div()
                    .id("collector-page-scroll")
                    .min_h_0()
                    .flex_1()
                    .px_8()
                    .pb_8()
                    .when(visible_items.is_empty(), |element| {
                        element.child(
                            div()
                                .size_full()
                                .flex()
                                .flex_col()
                                .items_center()
                                .justify_center()
                                .gap_2()
                                .child(
                                    div()
                                        .text_size(px(17.))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgba(LABEL_2))
                                        .child(if self.show_only_collector_duplicates {
                                            "没有重复项"
                                        } else {
                                            "Collector 为空"
                                        }),
                                )
                                .child(div().text_size(px(13.)).text_color(rgba(LABEL_3)).child(
                                    if self.show_only_collector_duplicates {
                                        "当前没有需要处理的重复内容。"
                                    } else {
                                        "选择图片或收集文字。"
                                    },
                                )),
                        )
                    })
                    .when(!visible_item_ids.is_empty(), |element| {
                        element.child(
                            uniform_list(
                                "collector-items-list",
                                row_count,
                                cx.processor(move |view, range: std::ops::Range<usize>, _, cx| {
                                    if range.end + 2 >= row_count {
                                        view.load_more_collector_items(cx);
                                    }
                                    range
                                        .map(|row| {
                                            let start = row * columns;
                                            let end = (start + columns).min(visible_item_ids.len());
                                            div().h(px(236.)).w_full().flex().gap_4().children(
                                                visible_item_ids[start..end].iter().filter_map(
                                                    |item_id| {
                                                        view.collector_items
                                                            .iter()
                                                            .find(|item| item.id == *item_id)
                                                            .map(|item| {
                                                                view.render_collector_item(item, cx)
                                                            })
                                                    },
                                                ),
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                }),
                            )
                            .size_full()
                            .track_scroll(collector_scroll_handle),
                        )
                    }),
            )
            .into_any_element()
    }

    fn render_collector_item(&self, item: &CollectorItem, cx: &mut Context<Self>) -> AnyElement {
        let item_id = item.id;
        let selected = self.selected_collector_items.contains(&item_id);
        let in_collector_draft = selected && self.draft_uses_collector();
        let (warning_color, warning_label) = match &item.duplicate {
            Some(CollectorDuplicate::Hash { target }) => {
                let target_label = target
                    .meme_name
                    .as_deref()
                    .map(|name| format!("Hash 重复 · {name}"))
                    .unwrap_or_else(|| "Hash 重复".to_owned());
                (Some(DANGER), Some(target_label))
            }
            Some(CollectorDuplicate::Similarity {
                target,
                cosine_distance,
            }) => {
                let similarity = ((1.0 - cosine_distance).clamp(0.0, 1.0) * 100.0) as f64;
                let target_label = target
                    .meme_name
                    .as_deref()
                    .map(|name| format!("疑似与「{name}」重复 · {similarity:.1}%"))
                    .unwrap_or_else(|| format!("疑似重复 · {similarity:.1}%"));
                (Some(WARNING), Some(target_label))
            }
            None => (None, None),
        };
        let preview = match &item.content {
            CollectorContent::Image { relative_path, .. } => self
                .storage_root
                .as_ref()
                .and_then(|root| {
                    MemeDatabase::resolve_media_path_from_root(root, relative_path).ok()
                })
                .map(|path| render_image_preview(path, 1.21))
                .unwrap_or_else(|| {
                    div()
                        .size_full()
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_sm()
                        .text_color(rgba(LABEL_3))
                        .child("无法预览")
                        .into_any_element()
                }),
            CollectorContent::Motion {
                relative_path,
                preview_relative_path,
                ..
            } => self
                .storage_root
                .as_ref()
                .and_then(|root| {
                    let media_path =
                        MemeDatabase::resolve_media_path_from_root(root, relative_path).ok()?;
                    let preview_path = preview_relative_path.as_ref().and_then(|path| {
                        MemeDatabase::resolve_media_path_from_root(root, path).ok()
                    });
                    Some(render_motion_preview(media_path, preview_path))
                })
                .unwrap_or_else(|| {
                    div()
                        .size_full()
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_sm()
                        .text_color(rgba(LABEL_3))
                        .child("无法预览")
                        .into_any_element()
                }),
            CollectorContent::Text { text } => div()
                .size_full()
                .p_4()
                .overflow_hidden()
                .bg(rgba(0x5856d61a))
                .text_color(rgb(0x4543b8))
                .text_size(px(15.))
                .line_height(px(22.))
                .font_weight(FontWeight::SEMIBOLD)
                .child(text.clone())
                .into_any_element(),
        };

        glass_card()
            .id(SharedString::from(format!("collector-item-{item_id}")))
            .relative()
            .w(px(210.))
            .h(px(220.))
            .overflow_hidden()
            .cursor_pointer()
            .tab_index(0)
            .focus(|style| style.border_2().border_color(rgb(ACCENT)))
            .when(selected, |card| card.border_2().border_color(rgb(ACCENT)))
            .when_some(warning_color, |card, color| {
                card.border_2().border_color(rgb(color))
            })
            .when(!selected && warning_color.is_none(), |card| {
                card.hover(|style| style.bg(rgba(GLASS_STRONG)))
            })
            .on_click(cx.listener(move |view, event: &gpui::ClickEvent, _, cx| {
                if event.standard_click() {
                    view.toggle_collector_item(item_id, cx);
                }
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |view, event, window, cx| {
                    view.open_collector_context_menu(item_id, event, window, cx)
                }),
            )
            .child(div().h(px(174.)).w_full().overflow_hidden().child(preview))
            .child(
                div().h(px(46.)).px_3().flex().items_center().child(
                    div()
                        .min_w_0()
                        .flex_1()
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(warning_color.map(rgb).unwrap_or_else(|| rgba(LABEL_2)))
                        .truncate()
                        .child(warning_label.unwrap_or_else(|| match &item.content {
                            CollectorContent::Image { .. } | CollectorContent::Motion { .. } => {
                                if in_collector_draft {
                                    "已在草稿 · 图片".to_owned()
                                } else {
                                    "图片".to_owned()
                                }
                            }
                            CollectorContent::Text { .. } => {
                                if in_collector_draft {
                                    "已在草稿 · 文字".to_owned()
                                } else {
                                    "文字".to_owned()
                                }
                            }
                        })),
                ),
            )
            .when(item.duplicate.is_none(), |card| {
                card.child(
                    div()
                        .absolute()
                        .top(px(10.))
                        .right(px(10.))
                        .p(px(4.))
                        .rounded(px(7.))
                        .bg(rgba(0xffffffd9))
                        .shadow(control_shadow())
                        .child(checkbox(
                            SharedString::from(format!("collector-select-{item_id}")),
                            selected,
                        )),
                )
            })
            .into_any_element()
    }

    fn render_collector_context_menu(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let state = self.collector_context_menu?;
        let item = self
            .collector_items
            .iter()
            .find(|item| item.id == state.item_id)?;
        let item_id = state.item_id;
        let mut menu = context_menu()
            .id("collector-context-menu")
            .on_mouse_down_out(cx.listener(Self::close_collector_context_menu));
        if matches!(item.duplicate, Some(CollectorDuplicate::Similarity { .. })) {
            menu = menu.child(
                context_menu_item("collector-not-duplicate", "这不是重复").on_click(cx.listener(
                    move |view, _, window, cx| {
                        view.dismiss_collector_similarity(item_id, window, cx)
                    },
                )),
            );
        }
        let menu = menu.child(
            context_menu_item("collector-delete", "删除")
                .text_color(rgb(DANGER))
                .on_click(cx.listener(move |view, _, window, cx| {
                    view.request_delete_collector_item(item_id, window, cx)
                })),
        );
        Some(
            deferred(
                anchored()
                    .position(state.position)
                    .anchor(Corner::TopLeft)
                    .snap_to_window_with_margin(px(8.))
                    .child(menu),
            )
            .with_priority(3)
            .into_any_element(),
        )
    }

    fn render_add_page(&self, cx: &mut Context<Self>) -> AnyElement {
        let image_processing = self.analyzing_images || self.detecting_characters;
        let collector_draft = self.draft_uses_collector();
        let has_images = self.draft_contents.iter().any(DraftContent::is_image);
        let has_contents = !self.draft_contents.is_empty();
        let mut content_group = glass_group().flex().flex_col();
        if !has_contents && !self.composing_text {
            content_group = content_group.child(self.render_empty_content_picker(cx));
        } else {
            if has_images {
                content_group = content_group.child(self.render_draft_image_gallery(cx));
            }
            for (index, content) in self.draft_contents.iter().enumerate() {
                let DraftContent::Text { text, .. } = content else {
                    continue;
                };
                content_group = content_group
                    .when(has_images || index > 0, |group| group.child(hairline()))
                    .child(self.render_draft_text(index, text, cx));
            }
            if self.composing_text {
                content_group = content_group
                    .when(has_contents, |group| group.child(hairline()))
                    .child(self.render_text_composer(cx));
            } else if !collector_draft || has_images {
                content_group = content_group
                    .child(hairline())
                    .child(self.render_content_toolbar(has_images, collector_draft, cx));
            }
        }

        div()
            .size_full()
            .id("add-page-scroll")
            .overflow_y_scroll()
            .px_8()
            .pb_8()
            .child(
                div()
                    .w_full()
                    .max_w(px(720.))
                    .flex()
                    .flex_col()
                    .gap_6()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(section_header("内容"))
                            .child(content_group),
                    )
                    .child(
                        div().flex().flex_col().child(section_header("信息")).child(
                            glass_group()
                                .flex()
                                .flex_col()
                                .child(field_row("名称", self.name_input.clone()))
                                .child(hairline())
                                .child(field_row("简介", self.description_input.clone()))
                                .child(hairline())
                                .child(self.render_tag_field(cx)),
                        ),
                    )
                    .child(
                        div().flex().justify_end().child(
                            primary_pill("save-meme")
                                .when(image_processing, |button| {
                                    button.opacity(0.45).cursor_default().tab_stop(false)
                                })
                                .when(!image_processing, |button| {
                                    button.on_click(cx.listener(Self::save_meme))
                                })
                                .child(if self.analyzing_images {
                                    "正在分析图片…"
                                } else if self.detecting_characters {
                                    "正在识别角色…"
                                } else {
                                    "保存到 Inbox"
                                }),
                        ),
                    ),
            )
            .into_any_element()
    }

    fn render_empty_content_picker(&self, cx: &mut Context<Self>) -> AnyElement {
        let processing = self.analyzing_images || self.detecting_characters || self.collecting;
        let image_label = if self.analyzing_images {
            "正在分析图片…"
        } else {
            "选择图片"
        };
        div()
            .w_full()
            .flex()
            .flex_col()
            .child(
                div()
                    .id("choose-images-empty")
                    .h(px(220.))
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap_3()
                    .bg(rgba(0x007aff0a))
                    .text_color(rgb(ACCENT))
                    .cursor_pointer()
                    .tab_index(0)
                    .focus(|style| style.bg(rgba(0x007aff16)))
                    .hover(|style| style.bg(rgba(0x007aff10)))
                    .active(|style| style.bg(rgba(0x007aff1c)))
                    .when(processing, |button| {
                        button.opacity(0.5).cursor_default().tab_stop(false)
                    })
                    .when(!processing, |button| {
                        button.on_click(cx.listener(Self::choose_images))
                    })
                    .child(
                        div()
                            .size(px(48.))
                            .rounded_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .bg(rgba(0x007aff14))
                            .text_size(px(28.))
                            .font_weight(FontWeight::MEDIUM)
                            .child("＋"),
                    )
                    .child(
                        div()
                            .text_size(px(16.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(image_label),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgba(LABEL_3))
                            .child("可一次选择多张"),
                    ),
            )
            .child(hairline())
            .child(
                div()
                    .h(px(52.))
                    .px_4()
                    .flex()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .flex_1()
                            .text_sm()
                            .text_color(rgba(LABEL_2))
                            .child("不需要图片？"),
                    )
                    .child(
                        content_action_button("begin-text-empty", false)
                            .when(processing, |button| {
                                button.opacity(0.45).cursor_default().tab_stop(false)
                            })
                            .when(!processing, |button| {
                                button.on_click(cx.listener(Self::begin_text_composer))
                            })
                            .child("Aa")
                            .child("添加文字"),
                    ),
            )
            .into_any_element()
    }

    fn render_text_composer(&self, cx: &mut Context<Self>) -> AnyElement {
        let has_text = !self.text_content_input.read(cx).text().trim().is_empty();
        div()
            .w_full()
            .px_4()
            .py_4()
            .flex()
            .flex_col()
            .gap_3()
            .key_context("TextComposer")
            .on_action(cx.listener(Self::confirm_text_content))
            .on_action(cx.listener(Self::cancel_text_composer_action))
            .child(
                div()
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("添加文字"),
            )
            .child(self.text_content_input.clone())
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_end()
                    .gap_2()
                    .child(
                        content_action_button("cancel-text-content", false)
                            .on_click(cx.listener(Self::cancel_text_composer))
                            .child("取消"),
                    )
                    .child(
                        content_action_button("confirm-text-content", true)
                            .when(!has_text, |button| {
                                button.opacity(0.45).cursor_default().tab_stop(false)
                            })
                            .when(has_text, |button| {
                                button.on_click(cx.listener(Self::add_text_content))
                            })
                            .child("添加"),
                    ),
            )
            .into_any_element()
    }

    fn render_content_toolbar(
        &self,
        has_images: bool,
        collector_draft: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let processing = self.analyzing_images || self.detecting_characters || self.collecting;
        let image_label = if self.analyzing_images {
            "正在分析…"
        } else {
            "图片"
        };
        let character_label = if self.detecting_characters {
            "正在识别…"
        } else {
            "识别角色"
        };
        div()
            .min_h(px(52.))
            .px_4()
            .py_2()
            .flex()
            .items_center()
            .gap_2()
            .when(!collector_draft, |toolbar| {
                toolbar
                    .child(
                        content_action_button("choose-more-images", true)
                            .when(processing, |button| {
                                button.opacity(0.45).cursor_default().tab_stop(false)
                            })
                            .when(!processing, |button| {
                                button.on_click(cx.listener(Self::choose_images))
                            })
                            .child("＋")
                            .child(image_label),
                    )
                    .child(
                        content_action_button("begin-text-content", false)
                            .when(processing, |button| {
                                button.opacity(0.45).cursor_default().tab_stop(false)
                            })
                            .when(!processing, |button| {
                                button.on_click(cx.listener(Self::begin_text_composer))
                            })
                            .child("Aa")
                            .child("文字"),
                    )
            })
            .child(div().flex_1())
            .when(has_images, |toolbar| {
                toolbar.child(
                    content_action_button("detect-characters", false)
                        .when(processing, |button| {
                            button.opacity(0.45).cursor_default().tab_stop(false)
                        })
                        .when(!processing, |button| {
                            button.on_click(cx.listener(Self::detect_characters))
                        })
                        .child(character_label),
                )
            })
            .into_any_element()
    }

    fn render_tag_field(&self, cx: &mut Context<Self>) -> AnyElement {
        let input_text = self.tags_input.read(cx).text();
        let suggestions = tag_suggestions(&input_text, &self.tags);
        let preview_tags = parse_tags(&input_text)
            .into_iter()
            .filter(|tag| split_tag(tag).is_some())
            .collect::<Vec<_>>();
        let preview_groups = group_tags(preview_tags.iter().map(String::as_str));
        let mut input_column = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap_2()
            .child(self.tags_input.clone());

        if !preview_groups.is_empty() {
            input_column = input_column.child(
                div()
                    .w_full()
                    .pt_1()
                    .child(render_tag_groups(preview_groups, false)),
            );
        }

        if !suggestions.is_empty() {
            let mut suggestion_list = div()
                .w_full()
                .rounded(px(8.))
                .overflow_hidden()
                .border_1()
                .border_color(rgba(EDGE_DARK))
                .bg(rgb(0xffffff))
                .shadow(control_shadow());
            for (index, tag) in suggestions.into_iter().enumerate() {
                let tag_name = tag.name.clone();
                suggestion_list = suggestion_list.child(
                    div()
                        .id(("tag-suggestion", index))
                        .h(px(30.))
                        .px_3()
                        .flex()
                        .items_center()
                        .text_sm()
                        .cursor_pointer()
                        .tab_index(0)
                        .focus(|style| style.bg(rgba(0x007aff1f)))
                        .hover(|style| style.bg(rgba(0x007aff12)))
                        .when(index > 0, |row| row.border_t_1().border_color(rgba(SEP)))
                        .on_click(cx.listener(move |view, _, window, cx| {
                            view.complete_tag(&tag_name, window, cx)
                        }))
                        .child(tag.name.clone()),
                );
            }
            input_column = input_column.child(suggestion_list);
        }

        group_row()
            .items_start()
            .child(
                div()
                    .w(px(64.))
                    .flex_none()
                    .pt(px(5.))
                    .text_sm()
                    .font_weight(FontWeight::MEDIUM)
                    .child("Tag"),
            )
            .child(input_column)
            .into_any_element()
    }

    fn complete_tag(&mut self, tag_name: &str, window: &mut Window, cx: &mut Context<Self>) {
        let input = self.tags_input.read(cx).text();
        let completed = complete_tag_input(&input, tag_name);
        self.tags_input
            .update(cx, |input, cx| input.set_text(completed, cx));
        window.focus(&self.tags_input.focus_handle(cx));
    }

    fn render_draft_image_gallery(&self, cx: &mut Context<Self>) -> AnyElement {
        let image_count = self
            .draft_contents
            .iter()
            .filter(|content| content.is_image())
            .count();
        let (draft_index, path, preview_path, similar_images) = self
            .draft_contents
            .iter()
            .enumerate()
            .filter_map(|(index, content)| match content {
                DraftContent::Image {
                    path,
                    similar_images,
                    ..
                } => Some((index, Some(path.as_path()), None, similar_images.as_slice())),
                DraftContent::Motion {
                    media_path,
                    preview_path,
                    ..
                } => Some((
                    index,
                    Some(media_path.as_path()),
                    preview_path.as_deref(),
                    &[][..],
                )),
                DraftContent::Text { .. } => None,
            })
            .nth(self.active_draft_image)
            .expect("active draft image must refer to an existing image");
        let file_name = path.map_or_else(
            || "无法预览".to_owned(),
            |path| {
                path.file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string())
            },
        );
        let preview = match path {
            Some(path) if preview_path.is_some() || is_image_path(path) => {
                render_motion_or_image_preview(
                    path.to_path_buf(),
                    preview_path.map(Path::to_path_buf),
                )
            }
            Some(path) => {
                render_motion_preview(path.to_path_buf(), preview_path.map(Path::to_path_buf))
            }
            None => div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .text_sm()
                .text_color(rgba(LABEL_3))
                .child("无法预览")
                .into_any_element(),
        };

        let selected_type = self.draft_contents[draft_index]
            .manual_type()
            .unwrap_or(ImageType::Unknown);
        let type_picker = group_row()
            .flex_wrap()
            .child(div().text_sm().child("图片类型"))
            .child(
                glass_pill("draft-image-type-auto")
                    .when(
                        self.draft_contents[draft_index].manual_type().is_none(),
                        |button| button.bg(rgba(0x007aff24)),
                    )
                    .child("自动判断")
                    .on_click(cx.listener(move |view, _, _, cx| {
                        match &mut view.draft_contents[draft_index] {
                            DraftContent::Image { manual_type, .. }
                            | DraftContent::Motion { manual_type, .. } => *manual_type = None,
                            _ => {}
                        }
                        cx.notify();
                    })),
            )
            .children(
                [
                    (ImageType::Unknown, "未知"),
                    (ImageType::Sticker, "Sticker"),
                    (ImageType::Illustration, "插画"),
                ]
                .into_iter()
                .enumerate()
                .map(|(index, (image_type, label))| {
                    glass_pill(("draft-image-type", index))
                        .when(
                            selected_type == image_type
                                && self.draft_contents[draft_index].manual_type().is_some(),
                            |button| button.bg(rgba(0x007aff24)),
                        )
                        .on_click(cx.listener(move |view, _, _, cx| {
                            if let Some(draft) = view.draft_contents.get_mut(draft_index) {
                                draft.set_manual_type(image_type);
                                cx.notify();
                            }
                        }))
                        .child(label)
                }),
            );
        let mut gallery = div()
            .w_full()
            .flex()
            .flex_col()
            .child(type_picker)
            .child(
                div()
                    .relative()
                    .w_full()
                    .h(px(360.))
                    .overflow_hidden()
                    .bg(rgba(0x3c3c430a))
                    .child(div().absolute().inset_0().p_4().child(preview))
                    .when(image_count > 1, |viewport| {
                        viewport.child(
                            div()
                                .absolute()
                                .inset_0()
                                .px_3()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    carousel_button("previous-draft-image")
                                        .on_click(cx.listener(Self::show_previous_draft_image))
                                        .child("‹"),
                                )
                                .child(
                                    carousel_button("next-draft-image")
                                        .on_click(cx.listener(Self::show_next_draft_image))
                                        .child("›"),
                                ),
                        )
                    })
                    .child(
                        div().absolute().top(px(12.)).right(px(12.)).child(
                            carousel_button("remove-active-draft-image")
                                .when(self.detecting_characters, |button| {
                                    button.opacity(0.45).cursor_default().tab_stop(false)
                                })
                                .when(!self.detecting_characters, |button| {
                                    button.on_click(cx.listener(move |view, _, _, cx| {
                                        view.remove_draft_content(draft_index, cx)
                                    }))
                                })
                                .child("✕"),
                        ),
                    ),
            )
            .child(
                div()
                    .h(px(38.))
                    .px_4()
                    .flex()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .min_w_0()
                            .flex_1()
                            .truncate()
                            .text_xs()
                            .text_color(rgba(LABEL_3))
                            .child(file_name),
                    )
                    .when(image_count > 1, |footer| {
                        footer.child(
                            div()
                                .flex_none()
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgba(LABEL_2))
                                .child(format!("{} / {image_count}", self.active_draft_image + 1)),
                        )
                    }),
            );

        if let Some(closest) = similar_images.first() {
            let similarity = ((1.0 - closest.cosine_distance).clamp(0.0, 1.0) * 100.0) as f64;
            let existing_name = closest.meme_name.as_deref().unwrap_or("未命名 Meme");
            let additional = similar_images.len().saturating_sub(1);
            let message = if additional == 0 {
                format!("疑似与「{existing_name}」重复 · 相似度 {similarity:.1}%")
            } else {
                format!(
                    "疑似与「{existing_name}」重复 · 相似度 {similarity:.1}% · 另有 {additional} 项"
                )
            };
            gallery = gallery.child(
                div()
                    .px_4()
                    .pb_3()
                    .flex()
                    .items_center()
                    .gap_2()
                    .text_xs()
                    .text_color(rgb(WARNING))
                    .child(div().size(px(6.)).rounded_full().bg(rgb(WARNING)))
                    .child(message),
            );
        }

        gallery.into_any_element()
    }

    fn render_draft_text(&self, index: usize, text: &str, cx: &mut Context<Self>) -> AnyElement {
        let preview = div()
            .flex()
            .items_center()
            .gap_3()
            .child(
                div()
                    .size(px(44.))
                    .flex_none()
                    .rounded(px(10.))
                    .bg(rgba(0x5856d61f))
                    .text_color(rgb(ACCENT))
                    .flex()
                    .items_center()
                    .justify_center()
                    .font_weight(FontWeight::BOLD)
                    .child("Aa"),
            )
            .child(div().flex_1().text_sm().truncate().child(text.to_owned()));
        group_row()
            .id(("draft-content", index))
            .child(div().flex_1().min_w_0().child(preview))
            .child(
                icon_button(("remove-draft", index))
                    .when(self.detecting_characters, |button| {
                        button.opacity(0.45).cursor_default().tab_stop(false)
                    })
                    .when(!self.detecting_characters, |button| {
                        button.on_click(
                            cx.listener(move |view, _, _, cx| view.remove_draft_content(index, cx)),
                        )
                    })
                    .child("✕"),
            )
            .into_any_element()
    }

    fn render_all_page(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let query = self.meme_search_input.read(cx).text();
        let search_error = self.meme_search.as_ref().err().map(ToString::to_string);
        let structured_indices = self
            .memes
            .iter()
            .enumerate()
            .filter(|(_, meme)| {
                if !self.structured_search_enabled || explicit_semantic_query(&query).is_some() {
                    return false;
                }
                let text_matches = self.meme_search.as_ref().is_ok_and(|expression| {
                    expression.as_ref().is_none_or(|expression| {
                        expression.matches(
                            meme,
                            self.pack_names.get(&meme.meme_pack_id).map(String::as_str),
                            self.meme_tags
                                .get(&meme.id)
                                .map(Vec::as_slice)
                                .unwrap_or(&[]),
                        )
                    })
                });
                text_matches
            })
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        let semantic_indices = self
            .semantic_search_results
            .as_ref()
            .map(|matches| {
                matches
                    .iter()
                    .filter_map(|matched| {
                        self.memes
                            .iter()
                            .position(|meme| meme.id == matched.meme_id)
                            .map(|index| (index, matched.similarity))
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let visible_indices = search::combine_match_indices(
            &structured_indices,
            &semantic_indices,
            self.structured_search_enabled,
            self.semantic_search_enabled,
        );
        let has_no_matches = search_error.is_none()
            && !self.semantic_searching
            && !query.trim().is_empty()
            && visible_indices.is_empty();

        let available_width = (window.viewport_size().width / px(1.)) - 300.;
        let columns = (available_width / 260.).floor().max(1.) as usize;
        let row_count = visible_indices.len().div_ceil(columns);
        let list_indices = visible_indices.clone();
        let scroll_handle = self.all_scroll_handle.clone();

        div()
            .size_full()
            .id("all-page-scroll")
            .px_8()
            .pb_8()
            .flex()
            .flex_col()
            .child(
                div()
                    .w(px(520.))
                    .max_w_full()
                    .flex_none()
                    .pb_5()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(self.meme_search_input.clone())
                            .child(
                                glass_pill("toggle-structured-search")
                                    .on_click(cx.listener(Self::toggle_structured_search))
                                    .when(!self.structured_search_enabled, |button| {
                                        button.opacity(0.45)
                                    })
                                    .child("结构化"),
                            )
                            .child(
                                glass_pill("toggle-semantic-search")
                                    .on_click(cx.listener(Self::toggle_semantic_search))
                                    .when(!self.semantic_search_enabled, |button| {
                                        button.opacity(0.45)
                                    })
                                    .child("语义"),
                            ),
                    )
                    .when(self.semantic_searching, |element| {
                        element.child(
                            div()
                                .px_2()
                                .text_xs()
                                .text_color(rgba(LABEL_2))
                                .child("正在进行语义搜索…"),
                        )
                    })
                    .when_some(search_error, |element, error| {
                        element.child(div().px_2().text_xs().text_color(rgb(DANGER)).child(error))
                    }),
            )
            .when(self.memes.is_empty(), |element| {
                element.child(
                    div()
                        .w_full()
                        .flex_1()
                        .flex()
                        .flex_col()
                        .items_center()
                        .justify_center()
                        .gap_2()
                        .child(
                            div()
                                .text_size(px(17.))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgba(LABEL_2))
                                .child("没有 Meme"),
                        )
                        .child(
                            div()
                                .text_size(px(13.))
                                .text_color(rgba(LABEL_3))
                                .child("从“添加”导入图片或文字，开始整理你的收藏。"),
                        )
                        .child(
                            div().pt_2().child(
                                glass_pill("empty-add")
                                    .on_click(cx.listener(|view, _, _, cx| {
                                        view.navigate(Page::Add, cx);
                                    }))
                                    .child("去添加"),
                            ),
                        ),
                )
            })
            .when(has_no_matches, |element| {
                element.child(
                    div()
                        .w_full()
                        .flex_1()
                        .flex()
                        .flex_col()
                        .items_center()
                        .justify_center()
                        .gap_2()
                        .child(
                            div()
                                .text_size(px(17.))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgba(LABEL_2))
                                .child("没有匹配的 Meme"),
                        )
                        .child(
                            div()
                                .text_size(px(13.))
                                .text_color(rgba(LABEL_3))
                                .child("尝试其他关键词。"),
                        ),
                )
            })
            .when(!visible_indices.is_empty(), |element| {
                element.child(
                    div().relative().flex_1().min_h_0().child(
                        uniform_list(
                            "all-memes-list",
                            row_count,
                            cx.processor(move |view, range: std::ops::Range<usize>, _, cx| {
                                if range.end + 2 >= row_count {
                                    view.load_more_memes(cx);
                                }
                                range
                                    .map(|row| {
                                        let start = row * columns;
                                        let end = (start + columns).min(list_indices.len());
                                        div().h(px(280.)).w_full().flex().gap_5().children(
                                            list_indices[start..end].iter().map(|&index| {
                                                let meme = &view.memes[index];
                                                view.render_meme(index, meme)
                                            }),
                                        )
                                    })
                                    .collect::<Vec<_>>()
                            }),
                        )
                        .size_full()
                        .track_scroll(scroll_handle),
                    ),
                )
            })
            .into_any_element()
    }

    fn render_meme(&self, index: usize, meme: &Meme) -> AnyElement {
        let tag_groups = self
            .meme_tags
            .get(&meme.id)
            .map(|tags| group_tags(tags.iter().map(|tag| tag.name.as_str())))
            .unwrap_or_default();
        let preview = meme
            .contents
            .iter()
            .find_map(|content| match content {
                MemeContent::Image(image) => self.storage_root.as_ref().and_then(|storage_root| {
                    MemeDatabase::resolve_media_path_from_root(storage_root, &image.relative_path)
                        .ok()
                        .map(|path| render_image_preview(path, 1.5))
                }),
                MemeContent::Motion(motion) => {
                    self.storage_root.as_ref().and_then(|storage_root| {
                        let media_path = MemeDatabase::resolve_media_path_from_root(
                            storage_root,
                            &motion.relative_path,
                        )
                        .ok()?;
                        let preview_path = motion.preview_relative_path.as_ref().and_then(|path| {
                            MemeDatabase::resolve_media_path_from_root(storage_root, path).ok()
                        });
                        // Unlike image previews, the video surface is intrinsically sized to
                        // its parent. The all-Meme card has no other height constraint, so give
                        // it the same fixed preview viewport as still images.
                        Some(
                            div()
                                .h(px(160.))
                                .w_full()
                                .child(render_motion_preview(media_path, preview_path))
                                .into_any_element(),
                        )
                    })
                }
                MemeContent::Text(_) => None,
            })
            .or_else(|| {
                meme.contents.iter().find_map(|content| match content {
                    MemeContent::Text(text) => Some(
                        div()
                            .h(px(160.))
                            .w_full()
                            .p_5()
                            .bg(rgba(0x5856d61a))
                            .text_color(rgb(0x4543b8))
                            .text_lg()
                            .font_weight(FontWeight::SEMIBOLD)
                            .flex()
                            .items_center()
                            .child(text.text.clone())
                            .into_any_element(),
                    ),
                    MemeContent::Image(_) => None,
                    MemeContent::Motion(_) => Some(
                        div()
                            .h(px(160.))
                            .w_full()
                            .bg(rgba(0x3c3c4314))
                            .text_color(rgba(LABEL_2))
                            .font_weight(FontWeight::SEMIBOLD)
                            .flex()
                            .items_center()
                            .justify_center()
                            .child("无法预览")
                            .into_any_element(),
                    ),
                })
            })
            .unwrap_or_else(|| {
                div()
                    .h(px(160.))
                    .w_full()
                    .bg(rgba(0x3c3c4314))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_color(rgba(LABEL_3))
                    .child("无法预览")
                    .into_any_element()
            });
        let title = meme
            .name
            .clone()
            .unwrap_or_else(|| "未命名 Meme".to_owned());
        let pack_name = self
            .pack_names
            .get(&meme.meme_pack_id)
            .cloned()
            .unwrap_or_else(|| "未知 MemePack".to_owned());
        glass_card()
            .id(("meme", index))
            .w(px(240.))
            .h(px(260.))
            .flex_none()
            .overflow_hidden()
            .cursor_pointer()
            .hover(|style| style.bg(rgba(GLASS_STRONG)))
            .child(preview)
            .child(
                div()
                    .p_4()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .truncate()
                            .child(title),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgba(LABEL_2))
                            .child(format!("{pack_name} · {} 个内容", meme.contents.len())),
                    )
                    .when_some(meme.description.as_ref(), |element, description| {
                        element.child(
                            div()
                                .text_xs()
                                .text_color(rgba(LABEL_2))
                                .truncate()
                                .child(description.clone()),
                        )
                    })
                    .when(!tag_groups.is_empty(), |element| {
                        element.child(
                            div()
                                .w_full()
                                .pt_2()
                                .child(render_tag_groups(tag_groups, true)),
                        )
                    }),
            )
            .into_any_element()
    }

    fn render_meme_packs_page(&self, cx: &mut Context<Self>) -> AnyElement {
        let meme_counts = self.memes.iter().fold(HashMap::new(), |mut counts, meme| {
            *counts.entry(meme.meme_pack_id).or_insert(0) += 1;
            counts
        });

        div()
            .size_full()
            .id("meme-packs-page-scroll")
            .overflow_y_scroll()
            .px_8()
            .pb_8()
            .when(self.meme_packs.is_empty(), |element| {
                element.child(
                    div()
                        .w_full()
                        .h_full()
                        .flex()
                        .flex_col()
                        .items_center()
                        .justify_center()
                        .gap_2()
                        .child(
                            div()
                                .text_size(px(17.))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgba(LABEL_2))
                                .child("没有 MemePack"),
                        )
                        .child(
                            div()
                                .text_size(px(13.))
                                .text_color(rgba(LABEL_3))
                                .child("MemePack 会显示在这里。"),
                        ),
                )
            })
            .when(!self.meme_packs.is_empty(), |element| {
                element.child(
                    glass_group().children(self.meme_packs.iter().enumerate().map(
                        |(index, pack)| {
                            let meme_count = meme_counts.get(&pack.id).copied().unwrap_or(0);
                            let pack_name = pack.name.clone();
                            let sticker_source = pack
                                .source
                                .as_ref()
                                .filter(|source| telegram::is_sticker_pack_source(source))
                                .cloned();
                            let pack_id = pack.id;
                            let syncing = self.telegram_sticker_syncing.contains(&pack_id);
                            div()
                                .flex()
                                .flex_col()
                                .when(index > 0, |element| element.child(hairline()))
                                .child(
                                    group_row()
                                        .id(("meme-pack", index))
                                        .cursor_pointer()
                                        .tab_index(0)
                                        .focus(|style| style.bg(rgba(0x007aff1f)))
                                        .hover(|style| style.bg(rgba(0x007aff12)))
                                        .active(|style| style.bg(rgba(0x007aff26)))
                                        .on_click(cx.listener(move |view, _, _, cx| {
                                            view.show_meme_pack(&pack_name, cx);
                                        }))
                                        .child(
                                            div()
                                                .size(px(38.))
                                                .flex_none()
                                                .rounded(px(9.))
                                                .bg(rgba(0x007aff14))
                                                .text_color(rgb(ACCENT))
                                                .flex()
                                                .items_center()
                                                .justify_center()
                                                .font_weight(FontWeight::BOLD)
                                                .child("▤"),
                                        )
                                        .child(
                                            div()
                                                .min_w_0()
                                                .flex_1()
                                                .flex()
                                                .flex_col()
                                                .gap_1()
                                                .child(
                                                    div()
                                                        .text_sm()
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .truncate()
                                                        .child(pack.name.clone()),
                                                )
                                                .when_some(
                                                    pack.description.as_ref(),
                                                    |element, description| {
                                                        element.child(
                                                            div()
                                                                .text_xs()
                                                                .text_color(rgba(LABEL_2))
                                                                .truncate()
                                                                .child(description.clone()),
                                                        )
                                                    },
                                                )
                                                .when_some(
                                                    sticker_source.as_ref(),
                                                    |element, source| {
                                                        element.child(
                                                            div()
                                                                .text_xs()
                                                                .text_color(rgb(ACCENT))
                                                                .truncate()
                                                                .child(source.clone()),
                                                        )
                                                    },
                                                ),
                                        )
                                        .child(
                                            div()
                                                .flex_none()
                                                .flex()
                                                .items_center()
                                                .gap_3()
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(rgba(LABEL_2))
                                                        .child(format!("{meme_count} 个 Meme")),
                                                )
                                                .when(sticker_source.is_some(), |element| {
                                                    element.child(
                                                        glass_pill(SharedString::from(format!(
                                                            "sync-sticker-pack-{pack_id}"
                                                        )))
                                                        .when(syncing, |button| {
                                                            button
                                                                .opacity(0.55)
                                                                .cursor_default()
                                                                .tab_stop(false)
                                                        })
                                                        .when(!syncing, |button| {
                                                            button.on_click(cx.listener(
                                                                move |view, _, _, cx| {
                                                                    cx.stop_propagation();
                                                                    view.check_sticker_pack_update(
                                                                        pack_id, cx,
                                                                    );
                                                                },
                                                            ))
                                                        })
                                                        .child(if syncing {
                                                            "检查中…"
                                                        } else {
                                                            "检查更新"
                                                        }),
                                                    )
                                                }),
                                        ),
                                )
                        },
                    )),
                )
            })
            .into_any_element()
    }

    fn render_settings_page(&self, cx: &mut Context<Self>) -> AnyElement {
        let storage = self
            .storage_root
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "未选择".to_owned());
        let storage_busy = self.analyzing_images
            || self.detecting_characters
            || self.collecting
            || self.opening_storage.is_some();
        let storage_section =
            div()
                .flex()
                .flex_col()
                .child(section_header("存储"))
                .child(
                    glass_group().child(
                        group_row()
                            .child(
                                div()
                                    .min_w_0()
                                    .flex_1()
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child("存储位置"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgba(LABEL_2))
                                            .truncate()
                                            .child(storage),
                                    )
                                    .child(div().text_xs().text_color(rgba(LABEL_3)).child(
                                        "更换位置会打开另一个资料库，不会自动迁移当前数据。",
                                    )),
                            )
                            .child(
                                glass_pill("change-storage")
                                    .when(storage_busy, |button| {
                                        button.opacity(0.45).cursor_default().tab_stop(false)
                                    })
                                    .when(!storage_busy, |button| {
                                        button.on_click(cx.listener(Self::choose_storage))
                                    })
                                    .child("更换位置"),
                            ),
                    ),
                )
                .when_some(self.opening_storage, |element, phase| {
                    element.child(self.render_storage_open_progress(phase))
                });
        let telegram_section = div()
            .flex()
            .flex_col()
            .child(section_header("Telegram Bot"))
            .child(
                glass_group()
                    .child(
                        group_row()
                            .id("telegram-enabled-row")
                            .cursor_pointer()
                            .tab_index(0)
                            .focus(|style| style.bg(rgba(0x007aff12)))
                            .hover(|style| style.bg(rgba(0x3c3c4308)))
                            .active(|style| style.bg(rgba(0x3c3c4312)))
                            .on_click(cx.listener(Self::toggle_telegram))
                            .child(
                                div()
                                    .min_w_0()
                                    .flex_1()
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child("接收 Telegram 图片"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgba(LABEL_2))
                                            .child(self.telegram_status_text(cx)),
                                    ),
                            )
                            .child(checkbox("telegram-enabled", self.telegram_enabled)),
                    )
                    .child(hairline())
                    .child(
                        group_row()
                            .items_start()
                            .child(
                                div()
                                    .w(px(64.))
                                    .flex_none()
                                    .pt_2()
                                    .text_sm()
                                    .font_weight(FontWeight::MEDIUM)
                                    .child("Bot Token"),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .child(
                                        div()
                                            .w_full()
                                            .flex()
                                            .items_center()
                                            .gap_2()
                                            .child(
                                                div()
                                                    .min_w_0()
                                                    .flex_1()
                                                    .child(self.telegram_token_input.clone()),
                                            )
                                            .child(
                                                glass_pill("toggle-telegram-token")
                                                    .on_click(cx.listener(
                                                        Self::toggle_telegram_token_visibility,
                                                    ))
                                                    .child(if self.telegram_token_revealed {
                                                        "隐藏"
                                                    } else {
                                                        "显示"
                                                    }),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgba(LABEL_3))
                                            .child("由 BotFather 提供，保存在本机。"),
                                    )
                                    .when_some(
                                        self.telegram_token_error.as_ref(),
                                        |element, error| {
                                            element.child(
                                                div()
                                                    .text_xs()
                                                    .text_color(rgb(DANGER))
                                                    .child(error.clone()),
                                            )
                                        },
                                    ),
                            ),
                    )
                    .child(
                        group_row().justify_end().child(
                            primary_pill("save-telegram-settings")
                                .on_click(cx.listener(Self::apply_telegram_settings))
                                .child("保存 Telegram 设置"),
                        ),
                    ),
            );

        let vlm_section = div()
            .flex()
            .flex_col()
            .child(section_header("VLM 语义化"))
            .child(
                glass_group()
                    .child(
                        group_row()
                            .child(div().w(px(110.)).child("Base URL"))
                            .child(div().flex_1().child(self.vlm_base_url_input.clone())),
                    )
                    .child(hairline())
                    .child(
                        group_row()
                            .child(div().w(px(110.)).child("API Key"))
                            .child(div().flex_1().child(self.vlm_api_key_input.clone())),
                    )
                    .child(hairline())
                    .child(
                        group_row()
                            .child(div().w(px(110.)).child("模型"))
                            .child(div().flex_1().child(self.vlm_model_input.clone())),
                    )
                    .child(hairline())
                    .child(
                        group_row()
                            .child(div().w(px(110.)).child("思考强度"))
                            .child(div().flex_1().child(self.vlm_reasoning_input.clone())),
                    )
                    .child(hairline())
                    .child(
                        group_row()
                            .child(
                                div().flex_1().child("发送 reasoning_effort").child(
                                    div()
                                        .text_xs()
                                        .text_color(rgba(LABEL_3))
                                        .child("关闭时不向网关发送思考强度参数。"),
                                ),
                            )
                            .child(
                                toggle_switch(
                                    "vlm-reasoning-enabled",
                                    self.vlm_settings.reasoning_enabled,
                                )
                                .on_click(cx.listener(Self::toggle_vlm_reasoning)),
                            ),
                    )
                    .child(
                        group_row().justify_end().child(
                            primary_pill("save-vlm-settings")
                                .on_click(cx.listener(Self::apply_vlm_settings))
                                .child("保存 VLM 设置"),
                        ),
                    ),
            );

        div()
            .size_full()
            .id("settings-page-scroll")
            .overflow_y_scroll()
            .px_8()
            .pb_8()
            .child(
                div()
                    .w_full()
                    .max_w(px(720.))
                    .flex()
                    .flex_col()
                    .gap_6()
                    .children([storage_section, telegram_section, vlm_section]),
            )
            .into_any_element()
    }
}

impl Drop for MemelithView {
    fn drop(&mut self) {
        if let Some(runtime) = self.telegram_runtime.take() {
            runtime.stop();
        }
    }
}

impl Render for MemelithView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.installed_models.is_none() {
            return self.render_model_setup(cx);
        }
        if self.storage_root.is_none() {
            return self.render_onboarding(cx);
        }

        let page = match self.page {
            Page::Collector => self.render_collector_page(window, cx),
            Page::Add => self.render_add_page(cx),
            Page::All => self.render_all_page(window, cx),
            Page::MemePacks => self.render_meme_packs_page(cx),
            Page::Semantics => self.render_semantics_page(cx),
            Page::Settings => self.render_settings_page(cx),
        };
        let collector_context_menu = self.render_collector_context_menu(cx);
        div()
            .id("memelith-root")
            .on_action(cx.listener(Self::focus_next))
            .on_action(cx.listener(Self::focus_previous))
            .size_full()
            .text_color(rgb(INK))
            .flex()
            .child(self.render_sidebar(cx))
            .child(
                div()
                    .min_w_0()
                    .h_full()
                    .flex_1()
                    .bg(rgba(CONTENT_BG))
                    .flex()
                    .flex_col()
                    .child(self.render_header())
                    .when_some(self.notice.as_ref(), |element, notice| {
                        element.child(div().px_8().pb_3().child(render_notice(notice)))
                    })
                    .child(div().min_h_0().flex_1().child(page)),
            )
            .when_some(collector_context_menu, |root, menu| root.child(menu))
            .into_any_element()
    }
}

fn analyze_selected_images(database: SharedDatabase, paths: Vec<PathBuf>) -> ImageAnalysisBatch {
    let database_handle = database.clone();
    let mut database = database.lock().expect("database lock poisoned");
    let results = paths
        .into_iter()
        .map(|path| {
            let result = database
                .find_similar_images(&path, DUPLICATE_IMAGE_MAX_COSINE_DISTANCE)
                .map_err(|error| error.to_string());
            ImageAnalysisResult { path, result }
        })
        .collect();
    drop(database);
    ImageAnalysisBatch {
        database: database_handle,
        results,
    }
}

fn collect_selected_images(database: SharedDatabase, paths: Vec<PathBuf>) -> CollectorImportBatch {
    let database_handle = database.clone();
    let mut database = database.lock().expect("database lock poisoned");
    let results = paths
        .into_iter()
        .map(|path| {
            let label = path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            let result = database
                .collect_image(&path)
                .map_err(|error| error.to_string());
            CollectorImportResult { label, result }
        })
        .collect();
    drop(database);
    CollectorImportBatch {
        database: database_handle,
        results,
    }
}

fn collect_text_item(database: SharedDatabase, text: String) -> CollectorImportBatch {
    let database_handle = database.clone();
    let mut database = database.lock().expect("database lock poisoned");
    let result = database
        .collect_text(text)
        .map_err(|error| error.to_string());
    CollectorImportBatch {
        database: database_handle,
        results: vec![CollectorImportResult {
            label: "文字".to_owned(),
            result,
        }],
    }
}

fn detect_draft_characters(
    sensor: Option<WaifuSensor>,
    storage_root: PathBuf,
    waifu_model_path: PathBuf,
    paths: Vec<PathBuf>,
) -> Result<CharacterDetectionBatch, String> {
    let mut sensor = match sensor {
        Some(sensor) => sensor,
        None => open_waifu_sensor(&storage_root, &waifu_model_path)
            .map_err(|error| error.to_string())?,
    };
    let top_one = NonZeroUsize::new(1).expect("one must be non-zero");
    let results = paths
        .into_iter()
        .map(|path| {
            let result = waifu_sensor::image::open(&path)
                .map_err(|error| error.to_string())
                .and_then(|image| {
                    sensor
                        .predict(&image, top_one)
                        .map_err(|error| error.to_string())
                })
                .map(|matches| matches.into_iter().next());
            CharacterDetectionResult { path, result }
        })
        .collect();
    Ok(CharacterDetectionBatch { sensor, results })
}

fn open_waifu_sensor(storage_root: &Path, model_path: &Path) -> waifu_sensor::Result<WaifuSensor> {
    let bundle = WaifuBuiltinAssets::bundle()?;
    let model_manifest = WaifuBuiltinAssets::model_manifest()?;
    WaifuModelManager::verify(&model_manifest, model_path)?;
    let classes = WaifuBuiltinAssets::model_classes()?;
    let tagger = MlDanbooruTagger::load_with_classes(
        model_path,
        &classes,
        bundle.feature_schema.clone(),
        WaifuExecutionPolicy::Auto,
    )?;
    let connection = waifu_sensor::rusqlite::Connection::open(
        storage_root.join(WAIFU_SENSOR_DATABASE_FILENAME),
    )?;
    WaifuSensor::open(connection, &bundle, tagger).map(|(sensor, _)| sensor)
}

fn open_library(
    storage_root: &Path,
    model_directory: &Path,
    mut progress: impl FnMut(StorageOpenPhase),
) -> Result<OpenedLibrary, UiError> {
    progress(StorageOpenPhase::LoadingModel);
    let model = ClipModel::load(model_directory, ExecutionPolicy::Auto)?;
    let database = Arc::new(Mutex::new(MemeDatabase::open_with_progress(
        storage_root,
        model,
        |stage| progress(stage.into()),
    )?));
    progress(StorageOpenPhase::LoadingLibrary);
    let mut database_guard = database
        .lock()
        .map_err(|_| memelith_core::Error::InvalidDatabase("database lock poisoned".to_owned()))?;
    let packs = database_guard.list_meme_packs()?;
    let inbox_id = if let Some(inbox) = packs.iter().find(|pack| pack.name == INBOX_NAME) {
        inbox.id
    } else {
        database_guard
            .create_meme_pack(NewMemePack {
                name: INBOX_NAME.to_owned(),
                description: Some("默认收件箱".to_owned()),
                author: None,
                source: None,
            })?
            .id
    };
    let packs = database_guard.list_meme_packs()?;
    let memes = database_guard.list_all_memes_page(0, LIBRARY_PAGE_SIZE)?;
    let memes_has_more = memes.len() == LIBRARY_PAGE_SIZE;
    let meme_tags = load_meme_tags(&database_guard)?;
    let tags = database_guard.list_tags()?;
    let collector_items = database_guard.list_collector_items_page(0, LIBRARY_PAGE_SIZE)?;
    let collector_items_has_more = collector_items.len() == LIBRARY_PAGE_SIZE;
    drop(database_guard);
    Ok(OpenedLibrary {
        database,
        inbox_id,
        memes,
        meme_tags,
        pack_names: packs
            .iter()
            .map(|pack| (pack.id, pack.name.clone()))
            .collect(),
        meme_packs: packs,
        tags,
        collector_items,
        memes_has_more,
        collector_has_more: collector_items_has_more,
    })
}

fn load_remaining_memes(
    database: &SharedDatabase,
    mut offset: usize,
) -> memelith_core::Result<Vec<Meme>> {
    let mut all = Vec::new();
    loop {
        let database = database.lock().map_err(|_| {
            memelith_core::Error::InvalidDatabase("database lock poisoned".to_owned())
        })?;
        let mut page = database.list_all_memes_page(offset, LIBRARY_PAGE_SIZE)?;
        drop(database);
        let count = page.len();
        all.append(&mut page);
        offset += count;
        if count < LIBRARY_PAGE_SIZE {
            return Ok(all);
        }
    }
}

fn load_library_snapshot(
    database: &SharedDatabase,
    recheck_collector: bool,
) -> Result<LibrarySnapshot, memelith_core::Error> {
    let mut database = database
        .lock()
        .map_err(|_| memelith_core::Error::InvalidDatabase("database lock poisoned".to_owned()))?;
    let packs = database.list_meme_packs()?;
    let memes = database.list_all_memes_page(0, LIBRARY_PAGE_SIZE)?;
    let memes_has_more = memes.len() == LIBRARY_PAGE_SIZE;
    let meme_tags = load_meme_tags(&database)?;
    let tags = database.list_tags()?;
    let mut collector_items = if recheck_collector {
        database.recheck_collector_items()?
    } else {
        database.list_collector_items_page(0, LIBRARY_PAGE_SIZE)?
    };
    let collector_has_more = collector_items.len() > LIBRARY_PAGE_SIZE;
    collector_items.truncate(LIBRARY_PAGE_SIZE);
    Ok(LibrarySnapshot {
        pack_names: packs
            .iter()
            .map(|pack| (pack.id, pack.name.clone()))
            .collect(),
        meme_packs: packs,
        memes,
        meme_tags,
        tags,
        collector_items,
        memes_has_more,
        collector_has_more,
    })
}

fn load_meme_tags(
    database: &MemeDatabase,
) -> Result<HashMap<Uuid, Vec<Tag>>, memelith_core::Error> {
    let mut meme_tags = HashMap::<Uuid, Vec<Tag>>::new();
    for (meme_id, effective_tag) in database.list_all_meme_effective_tags()? {
        meme_tags
            .entry(meme_id)
            .or_default()
            .push(effective_tag.tag);
    }
    Ok(meme_tags)
}

fn field_row(label: impl Into<SharedString>, input: Entity<TextInput>) -> AnyElement {
    group_row()
        .child(
            div()
                .w(px(64.))
                .flex_none()
                .text_sm()
                .font_weight(FontWeight::MEDIUM)
                .child(label.into()),
        )
        .child(div().flex_1().min_w_0().child(input))
        .into_any_element()
}

fn render_notice(notice: &Notice) -> AnyElement {
    let (dot, message) = match notice {
        Notice::Info(message) => (ACCENT, message),
        Notice::Success(message) => (SUCCESS, message),
        Notice::Warning(message) => (WARNING, message),
        Notice::Error(message) => (DANGER, message),
    };
    div()
        .w_full()
        .px_4()
        .py_3()
        .rounded(px(12.))
        .bg(rgba(GLASS_CARD))
        .border_1()
        .border_color(rgba(EDGE_DARK))
        .shadow(card_shadow())
        .flex()
        .items_center()
        .gap_3()
        .child(div().size(px(8.)).flex_none().rounded_full().bg(rgb(dot)))
        .child(div().text_sm().text_color(rgb(INK)).child(message.clone()))
        .into_any_element()
}

fn render_image_preview(path: PathBuf, target_aspect: f32) -> AnyElement {
    let show_background = image_needs_letterbox_background(&path, target_aspect);
    div()
        .h(px(160.))
        .w_full()
        .child(render_image_preview_layers(path, show_background))
        .into_any_element()
}

fn image_needs_letterbox_background(path: &Path, target_aspect: f32) -> bool {
    let Ok((width, height)) = image::image_dimensions(path) else {
        return false;
    };
    let aspect = width as f32 / height.max(1) as f32;
    (aspect - target_aspect).abs() > 0.08
}

fn render_image_preview_layers(path: PathBuf, show_background: bool) -> AnyElement {
    let image_id = SharedString::from(format!("image-preview-{}", path.display()));
    let mut element = div()
        .relative()
        .size_full()
        .flex_none()
        .overflow_hidden()
        .bg(rgba(0x3c3c4314));
    if show_background {
        element = element.child(
            div()
                .absolute()
                .inset_0()
                .size_full()
                .child(blurred_preview_image(path.clone())),
        );
    }
    element
        .child(
            img(path)
                .id(image_id)
                .absolute()
                .inset_0()
                .size_full()
                .object_fit(ObjectFit::Contain),
        )
        .into_any_element()
}

fn blurred_preview_image(path: PathBuf) -> impl IntoElement {
    img(move |window: &mut Window, cx: &mut App| {
        let cache = BLURRED_PREVIEW_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(image) = cache.lock().ok()?.get(&path).cloned() {
            return Some(Ok(image));
        }

        let resource = gpui::Resource::Path(path.clone().into());
        let original = window.use_asset::<gpui::ImgResourceLoader>(&resource, cx)?;
        let Ok(original) = original else {
            return None;
        };
        let size = original.size(0);
        let bytes = original.as_bytes(0)?.to_vec();
        let width = u32::from(size.width);
        let height = u32::from(size.height);
        let mut rgba = image::RgbaImage::from_raw(width, height, bytes)?;
        for pixel in rgba.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }

        // Blur a reduced copy so large originals do not make the UI pay for a
        // full-resolution convolution merely to fill the preview letterbox.
        let reduced = image::imageops::thumbnail(&rgba, 320, 220);
        let blurred = image::imageops::blur(&reduced, 18.0);
        let mut encoded = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(blurred)
            .write_to(&mut encoded, image::ImageFormat::Png)
            .ok()?;
        let image = Arc::new(gpui::Image::from_bytes(
            gpui::ImageFormat::Png,
            encoded.into_inner(),
        ));
        let rendered = image.use_render_image(window, cx)?;
        cache.lock().ok()?.insert(path.clone(), rendered.clone());
        Some(Ok(rendered))
    })
    .size_full()
    .object_fit(ObjectFit::Cover)
    .opacity(0.72)
}

fn is_image_path(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "gif" | "webp" | "bmp" | "tif" | "tiff")
    )
}

fn render_motion_or_image_preview(path: PathBuf, preview_path: Option<PathBuf>) -> AnyElement {
    if is_image_path(&path) {
        let show_background = image_needs_letterbox_background(&path, 1.5);
        render_image_preview_layers(path, show_background)
    } else {
        render_motion_preview(path, preview_path)
    }
}

fn render_motion_preview(path: PathBuf, preview_path: Option<PathBuf>) -> AnyElement {
    let background = preview_path.clone().map(|preview| {
        div()
            .absolute()
            .inset_0()
            .size_full()
            .child(blurred_preview_image(preview))
            .child(div().absolute().inset_0().bg(rgba(0x00000038)))
    });

    #[cfg(target_os = "macos")]
    let foreground = video_surface(path);
    #[cfg(not(target_os = "macos"))]
    let foreground = preview_path
        .clone()
        .map(|preview| img(preview).size_full().object_fit(ObjectFit::Contain))
        .unwrap_or_else(|| img(path).size_full().object_fit(ObjectFit::Contain));

    div()
        .relative()
        .size_full()
        .flex_none()
        .overflow_hidden()
        .bg(rgba(0x3c3c4314))
        .when_some(background, |element, background| element.child(background))
        .child(foreground)
        .into_any_element()
}

fn video_playback(path: PathBuf) -> Arc<VideoPlayback> {
    let cache = VIDEO_PLAYBACK_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut cache) = cache.lock() {
        Arc::clone(
            cache
                .entry(path.clone())
                .or_insert_with(|| VideoPlayback::new(path)),
        )
    } else {
        VideoPlayback::new(path)
    }
}

#[cfg(target_os = "macos")]
fn video_surface(path: PathBuf) -> impl IntoElement {
    VideoSurface::new(video_playback(path))
        .size_full()
        .object_fit(ObjectFit::Contain)
}

#[cfg(target_os = "macos")]
struct VideoSurface {
    playback: Arc<VideoPlayback>,
    object_fit: ObjectFit,
    style: StyleRefinement,
}

#[cfg(target_os = "macos")]
impl VideoSurface {
    fn new(playback: Arc<VideoPlayback>) -> Self {
        Self {
            playback,
            object_fit: ObjectFit::Contain,
            style: StyleRefinement::default(),
        }
    }

    fn object_fit(mut self, object_fit: ObjectFit) -> Self {
        self.object_fit = object_fit;
        self
    }
}

#[cfg(target_os = "macos")]
impl Styled for VideoSurface {
    fn style(&mut self) -> &mut StyleRefinement {
        &mut self.style
    }
}

#[cfg(target_os = "macos")]
impl Element for VideoSurface {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut style = Style::default();
        style.refine(&self.style);
        window.request_animation_frame();
        (window.request_layout(style, [], cx), ())
    }

    fn prepaint(
        &mut self,
        _global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        _window: &mut Window,
        _cx: &mut App,
    ) -> Self::PrepaintState {
    }

    fn paint(
        &mut self,
        _global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        _prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        _cx: &mut App,
    ) {
        let Some(frame) = self.playback.current_frame() else {
            return;
        };
        let image_size = size(
            DevicePixels::from(frame.width as u32),
            DevicePixels::from(frame.height as u32),
        );
        let image_bounds = self.object_fit.get_bounds(bounds, image_size);
        window.paint_surface(image_bounds, frame.pixel_buffer.clone());
    }
}

#[cfg(target_os = "macos")]
impl gpui::IntoElement for VideoSurface {
    type Element = Self;

    fn into_element(self) -> Self::Element {
        self
    }
}

#[cfg(target_os = "macos")]
impl VideoFrame {
    fn from_planes(width: usize, height: usize, y: &[u8], uv: &[u8]) -> Option<Self> {
        use core_foundation::{
            base::{CFType, TCFType},
            boolean::CFBoolean,
            dictionary::CFDictionary,
            string::CFString,
        };
        use core_video::pixel_buffer::{
            CVPixelBuffer, CVPixelBufferKeys, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        };

        let iosurface_properties = CFDictionary::<CFString, CFType>::from_CFType_pairs(&[]);
        let options = CFDictionary::<CFString, CFType>::from_CFType_pairs(&[
            (
                CFString::from(CVPixelBufferKeys::IOSurfaceProperties),
                iosurface_properties.as_CFType(),
            ),
            (
                CFString::from(CVPixelBufferKeys::MetalCompatibility),
                CFBoolean::true_value().as_CFType(),
            ),
        ]);
        let buffer = CVPixelBuffer::new(
            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            width,
            height,
            Some(&options),
        )
        .ok()?;
        if buffer.lock_base_address(0) != 0 {
            return None;
        }
        unsafe {
            let y_destination = buffer.get_base_address_of_plane(0).cast::<u8>();
            let uv_destination = buffer.get_base_address_of_plane(1).cast::<u8>();
            let y_stride = buffer.get_bytes_per_row_of_plane(0);
            let uv_stride = buffer.get_bytes_per_row_of_plane(1);
            for row in 0..height {
                std::ptr::copy_nonoverlapping(
                    y.as_ptr().add(row * width),
                    y_destination.add(row * y_stride),
                    width,
                );
            }
            for row in 0..height / 2 {
                std::ptr::copy_nonoverlapping(
                    uv.as_ptr().add(row * width),
                    uv_destination.add(row * uv_stride),
                    width,
                );
            }
        }
        buffer.unlock_base_address(0);
        Some(Self {
            width,
            height,
            pixel_buffer: buffer,
        })
    }
}

fn decode_video(path: PathBuf, playback: Arc<VideoPlayback>) {
    if let Err(error) = decode_video_loop(path.clone(), playback) {
        eprintln!("video playback failed for {}: {error}", path.display());
    }
}

#[cfg(target_os = "macos")]
fn decode_video_loop(path: PathBuf, playback: Arc<VideoPlayback>) -> Result<(), String> {
    use ffmpeg::software::scaling::{context::Context as ScalingContext, flag::Flags};
    use ffmpeg::util::{format::pixel::Pixel, frame::video::Video};
    use ffmpeg_next as ffmpeg;

    ffmpeg::init().map_err(|error| format!("FFmpeg initialization failed: {error}"))?;
    loop {
        let mut input = ffmpeg::format::input(&path)
            .map_err(|error| format!("cannot open {}: {error}", path.display()))?;
        let stream = input
            .streams()
            .best(ffmpeg::media::Type::Video)
            .ok_or_else(|| format!("no video stream in {}", path.display()))?;
        let stream_index = stream.index();
        let parameters = stream.parameters();
        let context = ffmpeg::codec::context::Context::from_parameters(parameters.clone())
            .map_err(|error| format!("cannot create decoder: {error}"))?;
        let mut decoder = if parameters.id() == ffmpeg::codec::Id::VP9 {
            // Telegram WebM stickers commonly carry an alpha plane. The bundled
            // libvpx decoder handles those streams more reliably than FFmpeg's
            // native VP9 decoder, while still exposing a normal video frame to
            // the scaler below.
            if let Some(codec) = ffmpeg::codec::decoder::find_by_name("libvpx-vp9") {
                context
                    .decoder()
                    .open_as(codec)
                    .and_then(|opened| opened.video())
            } else {
                context.decoder().video()
            }
        } else {
            context.decoder().video()
        }
        .map_err(|error| format!("cannot open decoder: {error}"))?;
        let source_width = decoder.width().max(2);
        let source_height = decoder.height().max(2);
        let longest_edge = source_width.max(source_height);
        let scale = (640.0 / longest_edge as f32).min(1.0);
        let target_width = ((source_width as f32 * scale).round() as u32).max(2) & !1;
        let target_height = ((source_height as f32 * scale).round() as u32).max(2) & !1;
        if target_width == 0 || target_height == 0 {
            return Err("video has invalid dimensions".to_owned());
        }
        // WebM stickers with alpha can change their decoded pixel format after
        // the first packet (for example YUVA420P -> YUV420P). Keep the scaler
        // tied to the actual frame format and recreate it when FFmpeg reports
        // an input change.
        let mut scaler: Option<ScalingContext> = None;
        let mut scaler_source: Option<(Pixel, u32, u32)> = None;
        let mut decoded = Video::empty();
        let mut scaled = Video::empty();
        let mut next_frame = std::time::Instant::now();
        for (packet_stream, packet) in input.packets() {
            if packet_stream.index() != stream_index {
                continue;
            }
            decoder
                .send_packet(&packet)
                .map_err(|error| format!("decoder packet error: {error}"))?;
            while decoder.receive_frame(&mut decoded).is_ok() {
                let now = std::time::Instant::now();
                if now < next_frame {
                    std::thread::sleep(next_frame.duration_since(now));
                }
                let source = (decoded.format(), decoded.width(), decoded.height());
                if scaler_source != Some(source) {
                    scaler = Some(
                        ScalingContext::get(
                            source.0,
                            source.1,
                            source.2,
                            Pixel::NV12,
                            target_width,
                            target_height,
                            Flags::BILINEAR,
                        )
                        .map_err(|error| format!("cannot create video scaler: {error}"))?,
                    );
                    scaler_source = Some(source);
                }
                scaler
                    .as_mut()
                    .expect("video scaler is initialized for the decoded frame")
                    .run(&decoded, &mut scaled)
                    .map_err(|error| format!("video scaling error: {error}"))?;
                let y_stride = scaled.stride(0);
                let uv_stride = scaled.stride(1);
                let y = copy_plane(
                    scaled.data(0),
                    y_stride,
                    target_height as usize,
                    target_width as usize,
                );
                let uv = copy_plane(
                    scaled.data(1),
                    uv_stride,
                    target_height as usize / 2,
                    target_width as usize,
                );
                if let Some(frame) =
                    VideoFrame::from_planes(target_width as usize, target_height as usize, &y, &uv)
                    && let Ok(mut current) = playback.frame.lock()
                {
                    *current = Some(Arc::new(frame));
                }
                next_frame = std::time::Instant::now() + Duration::from_millis(66);
            }
        }
        decoder
            .send_eof()
            .map_err(|error| format!("decoder EOF error: {error}"))?;
        while decoder.receive_frame(&mut decoded).is_ok() {}
        std::thread::sleep(Duration::from_millis(16));
    }
}

#[cfg(not(target_os = "macos"))]
fn decode_video_loop(_path: PathBuf, _playback: Arc<VideoPlayback>) -> Result<(), String> {
    Err("video playback is only available on macOS".to_owned())
}

fn copy_plane(source: &[u8], stride: usize, height: usize, width: usize) -> Vec<u8> {
    let mut result = vec![0; width * height];
    for row in 0..height {
        let source_start = row * stride;
        let destination_start = row * width;
        let available = source.len().saturating_sub(source_start).min(width);
        result[destination_start..destination_start + available]
            .copy_from_slice(&source[source_start..source_start + available]);
    }
    result
}

fn format_download_bytes(bytes: u64) -> String {
    const MEBIBYTE: f64 = 1024.0 * 1024.0;
    format!("{:.1} MiB", bytes as f64 / MEBIBYTE)
}

fn optional_input_text(value: &str) -> Option<String> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn explicit_semantic_query(query: &str) -> Option<&str> {
    query
        .strip_prefix("semantic:")
        .or_else(|| query.strip_prefix("clip:"))
        .map(str::trim)
        .filter(|query| !query.is_empty())
}

fn semantic_query_text(query: &str, enabled: bool) -> Option<&str> {
    if !enabled {
        return None;
    }
    let query = query.trim();
    let text = query
        .strip_prefix("semantic:")
        .or_else(|| query.strip_prefix("clip:"))
        .unwrap_or(query)
        .trim();
    (!text.is_empty()).then_some(text)
}

#[derive(Debug)]
struct TagGroup {
    key: String,
    values: Vec<String>,
}

fn split_tag(value: &str) -> Option<(&str, &str)> {
    let (key, value) = value.split_once(':')?;
    let key = key.trim();
    let value = value.trim();
    (!key.is_empty() && !value.is_empty()).then_some((key, value))
}

fn parse_tags(value: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    value
        .split([',', '，'])
        .filter_map(optional_input_text)
        .filter(|tag| seen.insert(tag.to_ascii_lowercase()))
        .collect()
}

fn parse_tag_input(value: &str) -> Result<Vec<String>, Vec<String>> {
    let mut seen = HashSet::new();
    let mut tags = Vec::new();
    let mut invalid = Vec::new();
    for tag in parse_tags(value) {
        let Some((key, value)) = split_tag(&tag) else {
            invalid.push(tag);
            continue;
        };
        let tag = format!("{key}:{value}");
        if seen.insert(tag.to_lowercase()) {
            tags.push(tag);
        }
    }
    if invalid.is_empty() {
        Ok(tags)
    } else {
        Err(invalid)
    }
}

fn group_tags<'a>(tags: impl IntoIterator<Item = &'a str>) -> Vec<TagGroup> {
    let mut groups = Vec::<TagGroup>::new();
    let mut group_indexes = HashMap::<String, usize>::new();
    let mut seen_values = HashMap::<String, HashSet<String>>::new();
    for tag in tags {
        let (key, value) = split_tag(tag).unwrap_or(("mixed", tag.trim()));
        if value.is_empty() {
            continue;
        }
        let normalized_key = key.to_lowercase();
        let index = *group_indexes
            .entry(normalized_key.clone())
            .or_insert_with(|| {
                let index = groups.len();
                groups.push(TagGroup {
                    key: key.to_owned(),
                    values: Vec::new(),
                });
                index
            });
        let normalized_value = value.to_lowercase();
        if seen_values
            .entry(normalized_key)
            .or_default()
            .insert(normalized_value)
        {
            groups[index].values.push(value.to_owned());
        }
    }
    groups
}

fn render_tag_groups(groups: Vec<TagGroup>, compact: bool) -> AnyElement {
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap_2()
        .children(groups.into_iter().map(move |group| {
            div()
                .w_full()
                .min_w_0()
                .flex()
                .items_start()
                .gap_2()
                .child(tag_label(group.key, true, compact))
                .child(
                    div()
                        .min_w_0()
                        .flex_1()
                        .flex()
                        .flex_wrap()
                        .gap_2()
                        .children(
                            group
                                .values
                                .into_iter()
                                .map(move |value| tag_label(value, false, compact)),
                        ),
                )
        }))
        .into_any_element()
}

fn tag_label(label: String, key: bool, compact: bool) -> Div {
    div()
        .h(if compact { px(22.) } else { px(26.) })
        .max_w_full()
        .px(if compact { px(9.) } else { px(11.) })
        .flex_none()
        .rounded_full()
        .bg(if key {
            rgba(0x3c3c4324)
        } else {
            rgba(0x3c3c4318)
        })
        .text_color(rgb(INK))
        .text_size(if compact { px(11.) } else { px(13.) })
        .when(key, |element| element.font_weight(FontWeight::MEDIUM))
        .flex()
        .items_center()
        .truncate()
        .child(label)
}

fn merge_tags(value: &str, additions: &[String]) -> (String, Vec<String>) {
    let mut tags = parse_tags(value);
    let mut seen = tags
        .iter()
        .map(|tag| tag.to_ascii_lowercase())
        .collect::<HashSet<_>>();
    let mut added = Vec::new();
    for addition in additions {
        if seen.insert(addition.to_ascii_lowercase()) {
            tags.push(addition.clone());
            added.push(addition.clone());
        }
    }
    let merged = if tags.is_empty() {
        String::new()
    } else {
        format!("{}, ", tags.join(", "))
    };
    (merged, added)
}

fn tag_suggestions<'a>(value: &str, tags: &'a [Tag]) -> Vec<&'a Tag> {
    let (fragment_start, query) = current_tag_fragment(value);
    if query.is_empty() {
        return Vec::new();
    }

    let selected = parse_tags(&value[..fragment_start])
        .into_iter()
        .map(|tag| tag.to_lowercase())
        .collect::<HashSet<_>>();
    let query = query.to_lowercase();
    let mut matches = tags
        .iter()
        .filter_map(|tag| {
            split_tag(&tag.name)?;
            let normalized_name = tag.name.to_lowercase();
            if selected.contains(&normalized_name) {
                return None;
            }
            normalized_name.find(&query).map(|position| (position, tag))
        })
        .collect::<Vec<_>>();
    matches.sort_by(|(left_position, left), (right_position, right)| {
        left_position
            .cmp(right_position)
            .then_with(|| left.name.to_lowercase().cmp(&right.name.to_lowercase()))
            .then_with(|| left.id.cmp(&right.id))
    });
    matches
        .into_iter()
        .take(MAX_TAG_SUGGESTIONS)
        .map(|(_, tag)| tag)
        .collect()
}

fn complete_tag_input(value: &str, tag_name: &str) -> String {
    let (fragment_start, _) = current_tag_fragment(value);
    let prefix = value[..fragment_start].trim_end();
    if prefix.is_empty() {
        format!("{tag_name}, ")
    } else {
        format!("{prefix} {tag_name}, ")
    }
}

fn current_tag_fragment(value: &str) -> (usize, &str) {
    let fragment_start = value
        .char_indices()
        .rev()
        .find(|(_, character)| matches!(character, ',' | '，'))
        .map(|(index, character)| index + character.len_utf8())
        .unwrap_or(0);
    (fragment_start, value[fragment_start..].trim())
}

fn main() {
    Application::new().run(|cx: &mut App| {
        input::init(cx);
        cx.bind_keys([
            KeyBinding::new("tab", FocusNext, None),
            KeyBinding::new("shift-tab", FocusPrevious, None),
            KeyBinding::new("enter", ConfirmTextContent, Some("TextComposer")),
            KeyBinding::new("escape", CancelTextComposer, Some("TextComposer")),
        ]);
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();
        let saved_storage = settings::load_storage_root();
        let saved_telegram = settings::load_telegram_settings();
        let saved_vlm = settings::load_vlm_settings();
        let bounds = Bounds::centered(None, size(px(1120.), px(760.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(820.), px(560.))),
                app_id: Some("org.memelith.app".to_owned()),
                window_background: WindowBackgroundAppearance::Blurred,
                titlebar: Some(gpui::TitlebarOptions {
                    title: Some(APPLICATION_NAME.into()),
                    appears_transparent: true,
                    traffic_light_position: Some(point(px(9.), px(9.))),
                }),
                ..Default::default()
            },
            |_, cx| cx.new(|cx| MemelithView::new(saved_storage, saved_telegram, saved_vlm, cx)),
        )
        .expect("failed to open the Memelith window");
        cx.activate(true);
    });
}

#[cfg(test)]
mod tests {
    use super::{optional_input_text, parse_tags};

    #[test]
    fn full_search_load_continues_after_already_loaded_pages_without_gaps() {
        struct Provider;
        impl memelith_core::EmbeddingProvider for Provider {
            fn model_id(&self) -> &str {
                "paging-test"
            }
            fn dimension(&self) -> usize {
                4
            }
            fn embed_text(
                &mut self,
                _: &str,
            ) -> Result<Vec<f32>, memelith_core::EmbeddingProviderError> {
                Ok(vec![1., 2., 3., 4.])
            }
            fn embed_image(
                &mut self,
                _: &image::DynamicImage,
            ) -> Result<Vec<f32>, memelith_core::EmbeddingProviderError> {
                Ok(vec![1., 2., 3., 4.])
            }
        }
        let directory = tempfile::tempdir().unwrap();
        let mut database = memelith_core::MemeDatabase::open(directory.path(), Provider).unwrap();
        let pack = database
            .create_meme_pack(memelith_core::NewMemePack {
                name: "pagination".to_owned(),
                description: None,
                author: None,
                source: None,
            })
            .unwrap();
        let total = super::LIBRARY_PAGE_SIZE * 3 + 7;
        for index in 0..total {
            database
                .create_meme(
                    pack.id,
                    memelith_core::NewMeme {
                        name: None,
                        description: None,
                        contents: vec![memelith_core::NewMemeContent::Text {
                            text: format!("record-{index}"),
                        }],
                    },
                )
                .unwrap();
        }
        let expected = database.list_all_memes().unwrap();
        let mut loaded = database
            .list_all_memes_page(0, super::LIBRARY_PAGE_SIZE)
            .unwrap();
        loaded.extend(
            database
                .list_all_memes_page(loaded.len(), super::LIBRARY_PAGE_SIZE)
                .unwrap(),
        );
        let shared = std::sync::Arc::new(std::sync::Mutex::new(database));
        loaded.extend(super::load_remaining_memes(&shared, loaded.len()).unwrap());
        assert_eq!(loaded, expected);
        assert_eq!(loaded.len(), total);
        assert_eq!(
            loaded
                .iter()
                .map(|meme| meme.id)
                .collect::<std::collections::HashSet<_>>()
                .len(),
            total
        );
        let query = super::search::SearchExpression::parse("text:=record-0")
            .unwrap()
            .unwrap();
        assert!(
            !loaded[..super::LIBRARY_PAGE_SIZE * 2]
                .iter()
                .any(|meme| query.matches(meme, None, &[]))
        );
        assert_eq!(
            loaded
                .iter()
                .filter(|meme| query.matches(meme, None, &[]))
                .count(),
            1
        );
        assert!(
            super::load_remaining_memes(&shared, total)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn explicit_semantic_queries_keep_legacy_prefixes_out_of_query_text() {
        assert_eq!(
            super::explicit_semantic_query("semantic:  惊讶  "),
            Some("惊讶")
        );
        assert_eq!(super::explicit_semantic_query("clip:cat"), Some("cat"));
        assert_eq!(super::explicit_semantic_query("clip:  "), None);
        assert_eq!(super::explicit_semantic_query("pack:collection"), None);
        assert_eq!(super::explicit_semantic_query("plain text"), None);
    }

    #[test]
    fn enabled_semantic_search_accepts_single_characters_and_structured_expressions() {
        for query in [
            "猫",
            "name:猫",
            "tag:reaction and not text:文字",
            "https://example.test",
        ] {
            assert_eq!(super::semantic_query_text(query, true), Some(query));
            assert_eq!(super::semantic_query_text(query, false), None);
        }
        assert_eq!(super::semantic_query_text("clip: 猫", true), Some("猫"));
        assert_eq!(super::semantic_query_text("semantic: 猫", true), Some("猫"));
        for query in ["", "  ", "clip: ", "semantic:"] {
            assert_eq!(super::semantic_query_text(query, true), None);
        }
    }

    #[test]
    fn parses_trimmed_case_insensitive_unique_tags() {
        assert_eq!(
            parse_tags(" Cat, reaction，cat, 中文， "),
            vec!["Cat", "reaction", "中文"]
        );
    }

    #[test]
    fn preserves_absence_for_blank_optional_fields() {
        assert_eq!(optional_input_text("  "), None);
        assert_eq!(optional_input_text("  title  "), Some("title".to_owned()));
    }
}
