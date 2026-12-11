//! Parameters for the seven screen recognizers, embedded in both Windows builds.
use serde::{Deserialize, Serialize};
use std::{ops::RangeInclusive, sync::LazyLock};

pub(super) static CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    serde_json::from_str(include_str!("parameters.json")).expect("bundled special block parameters")
});

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum SpecialKind {
    SilverPillar,
    VinylRecord,
    RubiksCube,
    ConvenienceStore,
    MedicineBottle,
    MusicBox,
    WeChatPay,
}

impl SpecialKind {
    pub fn bonus_points(self) -> Option<i32> {
        match self {
            Self::RubiksCube => Some(CATALOG.rubiks_cube.bonus_points),
            Self::ConvenienceStore => Some(CATALOG.convenience_store.bonus_points),
            Self::MusicBox => Some(CATALOG.music_box.bonus_points),
            Self::WeChatPay => Some(CATALOG.wechat_pay.bonus_points),
            Self::SilverPillar | Self::VinylRecord | Self::MedicineBottle => None,
        }
    }
}

#[derive(Deserialize)]
pub(super) struct Catalog {
    pub silver_pillar: SilverPillar,
    pub vinyl_record: VinylRecord,
    pub rubiks_cube: RubiksCube,
    pub convenience_store: ConvenienceStore,
    pub medicine_bottle: MedicineBottle,
    pub music_box: MusicBox,
    pub wechat_pay: WeChatPay,
}

#[derive(Deserialize)]
pub(super) struct SilverPillar {
    pub ring_width_to_height: RangeInclusive<f64>,
    pub inner_diameter_fraction: RangeInclusive<f64>,
    pub min_axis_ratio_agreement: f64,
    pub min_dark_groove_fraction: f64,
    pub min_groove_contrast: f64,
}

#[derive(Deserialize)]
pub(super) struct VinylRecord {
    pub label_width_to_height: RangeInclusive<f64>,
    pub disc_width_to_height: RangeInclusive<f64>,
    pub min_disc_to_label_width: f64,
    pub max_label_offset_x_fraction: f64,
    pub max_label_offset_y_fraction: f64,
}

#[derive(Deserialize)]
pub(super) struct RubiksCube {
    pub bonus_points: i32,
    pub min_top_tiles: usize,
    pub min_side_columns: usize,
}

#[derive(Deserialize)]
pub(super) struct ConvenienceStore {
    pub bonus_points: i32,
    pub min_stripe_thickness_at_reference: f64,
    pub stripe_band_width_to_height: RangeInclusive<f64>,
}

#[derive(Deserialize)]
pub(super) struct MedicineBottle {
    pub min_body_height_to_width: f64,
    pub cap_width_to_height: RangeInclusive<f64>,
    pub min_cap_to_body_width: f64,
    pub max_cap_to_body_width: f64,
    pub min_blue_label_fraction: f64,
    pub lid_to_body_width: f64,
    pub lid_to_base_in_body_widths: f64,
}

#[derive(Deserialize)]
pub(super) struct MusicBox {
    pub bonus_points: i32,
    pub min_pink_fraction: f64,
    pub min_gold_fraction: f64,
    pub min_pink_gold_cream_fraction: f64,
}

#[derive(Deserialize)]
pub(super) struct WeChatPay {
    pub bonus_points: i32,
    pub green_hue: RangeInclusive<i32>,
    pub logo_width_to_height: RangeInclusive<f64>,
    pub min_inner_brightness: i32,
    pub roof_from_facade_sign: [f64; 2],
    pub min_green_area_at_reference: f64,
    pub min_white_area_at_reference: f64,
}
