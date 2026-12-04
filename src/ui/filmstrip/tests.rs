use super::*;

#[test]
fn prefetch_prioritizes_visible_neighbors_then_nearby_offscreen_frames() {
    let visible = [0, 1, 3, 7, 9, 10, 11, 14];
    assert_eq!(
        prefetch_order(&visible, Some(7), 1, 5),
        [7, 9, 3, 10, 1, 11, 0, 14],
    );
    assert_eq!(prefetch_order(&visible, Some(0), 4, 3), [9, 10, 11],);
    // Unstarring the active frame leaves it selected, but never queues a hidden tile.
    assert_eq!(prefetch_order(&visible, Some(8), 3, 3)[..3], [9, 10, 7]);
    let large: Vec<_> = (0..150).collect();
    let order = prefetch_order(&large, Some(50), 15, 90);
    assert_eq!(&order[..5], [50, 51, 49, 52, 48]);
    assert_eq!(order.len(), 90);
    assert_eq!(order.iter().collect::<HashSet<_>>().len(), 90);
}

#[test]
fn viewport_limits_tiles_for_large_rolls_and_clamps_overscroll() {
    assert_eq!(strip_viewport(0, 0., 760.), 0..0);
    assert_eq!(strip_viewport(2, 900., 760.), 0..2);
    assert_eq!(strip_viewport(500, 0., 760.), 0..7);
    assert_eq!(strip_viewport(500, 5. * CARD_STRIDE, 760.), 4..12);
    let end = strip_viewport(500, 100_000., 760.);
    assert_eq!(end.end, 500);
    assert!(end.len() <= 8);
}

#[test]
fn thumbnail_cache_evicts_the_least_recently_used_entry() {
    let mut cache = ThumbnailCache::default();
    let image = render_image(RgbaImage::new(1, 1), None);
    for index in 0..THUMB_CAPACITY {
        assert!(
            cache
                .insert(index.to_string().into(), image.clone(), false)
                .is_none()
        );
    }
    cache.touch(Path::new("0"));
    assert!(cache.insert("extra".into(), image, false).is_some());
    assert_eq!(cache.images.len(), THUMB_CAPACITY);
    assert_eq!(cache.lru.len(), THUMB_CAPACITY);
    assert!(cache.images.contains_key(Path::new("0")));
    assert!(!cache.images.contains_key(Path::new("1")));
}

#[test]
fn edited_thumbnail_wins_over_a_late_decode() {
    let mut cache = ThumbnailCache::default();
    let path = PathBuf::from("frame.png");
    let raw = render_image(RgbaImage::new(1, 1), None);
    let edited = render_image(RgbaImage::new(2, 1), None);
    cache.failed.insert(path.clone());
    cache.insert(path.clone(), edited.clone(), true);
    cache.insert(path.clone(), raw, false);
    assert!(Arc::ptr_eq(&cache.images[&path].image, &edited));
    assert!(!cache.failed.contains(&path));
    assert_eq!(cache.lru.len(), 1);
}

#[test]
fn superseded_metadata_saves_never_overwrite_the_latest_stars() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path();
    std::fs::write(path.join("a.png"), []).unwrap();
    std::fs::write(path.join("b.png"), []).unwrap();
    let mut roll = Roll::open(path).unwrap();
    let lane = Arc::new(MetadataLane::default());

    roll.toggle_star(0);
    let first = PendingMetadata::new(&roll, &lane);
    roll.toggle_star(0);
    roll.toggle_star(1);
    let latest = PendingMetadata::new(&roll, &lane);
    assert!(first.save().is_none());
    assert_eq!(latest.save(), Some(Ok(())));
    assert!(first.save().is_none());
    assert_eq!(
        Roll::open(path)
            .unwrap()
            .frames
            .iter()
            .map(|frame| frame.starred)
            .collect::<Vec<_>>(),
        [false, true]
    );
}
