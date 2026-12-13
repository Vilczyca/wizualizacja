from collections import defaultdict

from PIL import Image
from pyarrow import feather
from tqdm import tqdm

from be.config import settings

GRID_SIZE = settings.ATLAS_GRID_SIZE
SOURCE_TILE_SIZE = settings.ATLAS_TILE_SIZE
THUMB_TILE_SIZE = 16
TILES_PER_ATLAS = GRID_SIZE * GRID_SIZE
ATLAS_SIZE = GRID_SIZE * THUMB_TILE_SIZE


def main() -> None:
    if not settings.VIZ_DATA_PATH.exists():
        raise FileNotFoundError(f"Brak pliku wizualizacji: {settings.VIZ_DATA_PATH}.")
    if not settings.ATLASES_DIR.exists():
        raise FileNotFoundError(f"Brak katalogu atlasów: {settings.ATLASES_DIR}.")

    table = feather.read_table(
        settings.VIZ_DATA_PATH,
        columns=["cluster", "atlas_id", "tile_index"],
    )
    cluster_ids = table.column("cluster").to_numpy(zero_copy_only=False)
    source_atlas_ids = table.column("atlas_id").to_numpy(zero_copy_only=False)
    source_tile_indices = table.column("tile_index").to_numpy(zero_copy_only=False)

    tile_counts: dict[int, int] = defaultdict(int)
    tiles_by_source: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)

    for cluster_id, atlas_id, source_tile_index in zip(
        cluster_ids, source_atlas_ids, source_tile_indices, strict=True
    ):
        cluster_id = int(cluster_id)
        atlas_id = int(atlas_id)
        source_tile_index = int(source_tile_index)
        if atlas_id < 0 or source_tile_index < 0:
            continue

        cluster_tile_index = tile_counts[cluster_id]
        tile_counts[cluster_id] += 1
        page_index, page_tile_index = divmod(cluster_tile_index, TILES_PER_ATLAS)
        tiles_by_source[atlas_id].append(
            (cluster_id, page_index, page_tile_index, source_tile_index)
        )

    pages_by_cluster = {
        cluster_id: [
            Image.new("RGB", (ATLAS_SIZE, ATLAS_SIZE), color=(0, 0, 0))
            for _ in range((count + TILES_PER_ATLAS - 1) // TILES_PER_ATLAS)
        ]
        for cluster_id, count in tile_counts.items()
    }

    for source_atlas_id, tiles in tqdm(
        tiles_by_source.items(),
        total=len(tiles_by_source),
        desc="Przepakowywanie atlasów",
    ):
        source_path = settings.ATLASES_DIR / f"atlas_{source_atlas_id:04d}.webp"
        with Image.open(source_path) as source:
            source.load()
            for cluster_id, page_index, page_tile_index, source_tile_index in tiles:
                source_left = (source_tile_index % GRID_SIZE) * SOURCE_TILE_SIZE
                source_top = (source_tile_index // GRID_SIZE) * SOURCE_TILE_SIZE
                tile = source.crop(
                    (
                        source_left,
                        source_top,
                        source_left + SOURCE_TILE_SIZE,
                        source_top + SOURCE_TILE_SIZE,
                    )
                )
                thumbnail = tile.resize(
                    (THUMB_TILE_SIZE, THUMB_TILE_SIZE),
                    resample=Image.Resampling.LANCZOS,
                )
                page_left = (page_tile_index % GRID_SIZE) * THUMB_TILE_SIZE
                page_top = (page_tile_index // GRID_SIZE) * THUMB_TILE_SIZE
                pages_by_cluster[cluster_id][page_index].paste(
                    thumbnail, (page_left, page_top)
                )
                tile.close()
                thumbnail.close()

    settings.CLUSTER_ATLASES_DIR.mkdir(parents=True, exist_ok=True)
    generated_count = 0
    for cluster_id, pages in pages_by_cluster.items():
        for page_index, page in enumerate(pages):
            output_path = settings.CLUSTER_ATLASES_DIR / (
                f"cluster_{cluster_id}_atlas_{page_index}.webp"
            )
            temporary_path = output_path.with_suffix(".webp.tmp")
            page.save(temporary_path, format="WEBP", quality=80, method=4)
            temporary_path.replace(output_path)
            page.close()
            generated_count += 1

    print(
        f"Wygenerowano {generated_count} stron miniatur dla "
        f"{len(pages_by_cluster)} klastrów w {settings.CLUSTER_ATLASES_DIR}."
    )


if __name__ == "__main__":
    main()
