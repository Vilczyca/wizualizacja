import {
  useCallback,
  useMemo,
  useRef,
  useState,
  useEffect,
  type ComponentRef,
  type FormEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { Canvas } from "@react-three/fiber";
import { GizmoHelper, GizmoViewport, OrbitControls } from "@react-three/drei";
import { PointCloud, type PointCloudStats } from "./PointCloud";
import { ZoomControl } from "../ui/ZoomControl";
import {
  API_BASE_URL,
  loadClusters,
  loadMeta,
  loadUserSamples,
  loadPoints,
  loadSample,
  type ClusterInfo,
  type ClusterLocation,
  type DatasetMeta,
  type Point,
  type UserSample,
} from "../../api";

const MIN_DISTANCE = 0.5;
const MAX_DISTANCE = 200;
const CLUSTER_DETAIL_ZOOM = 30;
const CLUSTER_FOCUS_ZOOM = 45;
const COORDINATE_SEARCH_ZOOM = 82;
const GIZMO_MARGIN = 88;
const GIZMO_HOVER_RADIUS = 64;
const LEGEND_LEFT = 156;
const LEGEND_WIDTH = 120;
const coordinateFormatter = new Intl.NumberFormat("pl-PL", {
  maximumFractionDigits: 6,
});


function formatRange(min: number | undefined, max: number | undefined) {
  if (min === undefined || max === undefined) return "[—, —]";
  return `[${coordinateFormatter.format(min)}, ${coordinateFormatter.format(max)}]`;
}

function parseCoordinateInput(raw: string): number {
  const normalized = raw
    .trim()
    .replace(/\u2212/g, "-")
    .replace(/\s+/g, "")
    .replace(",", ".");
  if (normalized === "") return NaN;
  return Number(normalized);
}

function findNearestClusterId(
  points: Point[],
  x: number,
  y: number,
  z: number,
): number | null {
  let nearestClusterId: number | null = null;
  let nearestDistance = Infinity;
  for (let i = 0; i < points.length; i++) {
    const point = points[i];
    const distance =
      (point.x - x) ** 2 + (point.y - y) ** 2 + (point.z - z) ** 2;
    if (distance < nearestDistance) {
      nearestDistance = distance;
      nearestClusterId = point.cluster;
    }
  }
  return nearestClusterId;
}

function distanceToZoom(distance: number) {
  return (
    (100 * Math.log(MAX_DISTANCE / distance)) /
    Math.log(MAX_DISTANCE / MIN_DISTANCE)
  );
}

function zoomToDistance(zoom: number) {
  return MAX_DISTANCE * (MIN_DISTANCE / MAX_DISTANCE) ** (zoom / 100);
}

function formatCaption(caption: string): { summary: string; details?: string } {
  let value: unknown = caption;
  for (let i = 0; i < 2 && typeof value === "string"; i++) {
    try {
      value = JSON.parse(value) as unknown;
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
      break;
    }
  }
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    const description = "description" in value && typeof value.description === "string"
      ? value.description
      : "";
    return { summary: description, details: JSON.stringify(value, null, 2) };
  }
  return { summary: caption };
}

type Scene3DProps = {
  uploadedSamples: UserSample[];
};

type PreviewDetails = {
  image_url: string;
  category: string;
  caption: string;
  x: number;
  y: number;
  z: number;
  cluster?: number;
  fallback_image_url?: string;
  idx?: number;
  sample_idx?: string;
  image_path?: string;
  video_id?: string;
  atlas_id?: number;
  tile_index?: number;
  id?: string;
  created_at?: string;
};

export function Scene3D({ uploadedSamples }: Scene3DProps) {
  const controlsRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const [points, setPoints] = useState<Point[] | null>(null);
  const [clusters, setClusters] = useState<ClusterInfo[] | null>(null);
  const [meta, setMeta] = useState<DatasetMeta | null>(null);
  const [selectedClusterId, setSelectedClusterId] = useState<number | null>(null);
  const [focusedPointIndex, setFocusedPointIndex] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedSample, setSelectedSample] = useState<PreviewDetails | null>(null);
  const [previewUsesThumbnail, setPreviewUsesThumbnail] = useState(false);
  const [previewImageError, setPreviewImageError] = useState(false);
  const [sampleLoading, setSampleLoading] = useState(false);
  const [sampleError, setSampleError] = useState<string | null>(null);
  const [savedUserSamples, setSavedUserSamples] = useState<UserSample[]>([]);
  const [userSamplesError, setUserSamplesError] = useState<string | null>(null);
  const [zoom, setZoom] = useState(distanceToZoom(50));
  const [cameraPosition, setCameraPosition] = useState<[number, number, number]>([
    0, 0, 50,
  ]);
  const [isGizmoHovered, setIsGizmoHovered] = useState(false);
  const [pointStats, setPointStats] = useState<PointCloudStats | null>(null);
  const [coordinateQuery, setCoordinateQuery] = useState({ x: "", y: "", z: "" });
  const [coordinateSearchError, setCoordinateSearchError] = useState<string | null>(
    null,
  );
  const [coordinateSearchResult, setCoordinateSearchResult] = useState<string | null>(
    null,
  );
  const lastFocusedUploadId = useRef<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([loadPoints(), loadClusters(), loadMeta()])
      .then(([loadedPoints, loadedClusters, loadedMeta]) => {
        if (!active) return;
        const { min, max } = loadedMeta.bounds;
        if (
          min.length !== 3 ||
          max.length !== 3 ||
          min.some((value, i) => !Number.isFinite(value) || !Number.isFinite(max[i]) || value > max[i]) ||
          Math.max(...max.map((value, i) => value - min[i])) <= 0 ||
          loadedMeta.atlas_grid_size <= 0 ||
          loadedMeta.atlas_tile_size <= 0
        ) {
          throw new Error("Nieprawidłowe metadane zakresu lub atlasów z API.");
        }
        setPoints(loadedPoints);
        setClusters(loadedClusters);
        setMeta(loadedMeta);
      })
      .catch((err: unknown) => {
        if (active) {
          setError(
            err instanceof Error ? err.message : "Błąd pobierania danych",
          );
        }
      });

    return () => {
      active = false;
    };
  }, []);

  const sceneTransform = useMemo(() => {
    if (!meta) return null;
    const { min, max } = meta.bounds;
    return {
      center: [
        (min[0] + max[0]) / 2,
        (min[1] + max[1]) / 2,
        (min[2] + max[2]) / 2,
      ] as [number, number, number],
      scale: 20 / Math.max(...max.map((value, i) => value - min[i])),
    };
  }, [meta]);

  useEffect(() => {
    let active = true;
    loadUserSamples()
      .then((samples) => {
        if (active) setSavedUserSamples(samples);
      })
      .catch((err: unknown) => {
        if (active) {
          setUserSamplesError(
            err instanceof Error
              ? err.message
              : "Nie udało się pobrać wcześniej dodanych zdjęć",
          );
        }
      });

    return () => {
      active = false;
    };
  }, []);

  const userSamples = useMemo(() => {
    const samplesById = new Map<string, UserSample>();
    savedUserSamples.forEach((sample) => samplesById.set(sample.id, sample));
    uploadedSamples.forEach((sample) => samplesById.set(sample.id, sample));
    return Array.from(samplesById.values());
  }, [savedUserSamples, uploadedSamples]);

  const clusterLocations = useMemo(() => {
    if (!points || !clusters) return [];

    const sums = new Map<
      number,
      { x: number; y: number; z: number; count: number }
    >();

    points.forEach((point) => {
      const current = sums.get(point.cluster) ?? { x: 0, y: 0, z: 0, count: 0 };
      current.x += point.x;
      current.y += point.y;
      current.z += point.z;
      current.count++;
      sums.set(point.cluster, current);
    });

    return clusters.flatMap((cluster) => {
      const sum = sums.get(cluster.id);
      if (!sum || sum.count === 0) return [];

      return [
        {
          ...cluster,
          x: sum.x / sum.count,
          y: sum.y / sum.count,
          z: sum.z / sum.count,
        },
      ];
    });
  }, [clusters, points]);

  const handlePointSelect = useCallback(async (idx: number) => {
    setSelectedSample(null);
    setPreviewUsesThumbnail(false);
    setPreviewImageError(false);
    setSampleError(null);
    setSampleLoading(true);

    try {
      const sample = await loadSample(idx);
      setSelectedSample(sample);
    } catch (err) {
      setSampleError(
        err instanceof Error ? err.message : "Nie udało się pobrać szczegółów kadru",
      );
    } finally {
      setSampleLoading(false);
    }
  }, []);

  const handleUserSampleSelect = useCallback((sample: UserSample) => {
    setPreviewUsesThumbnail(false);
    setPreviewImageError(false);
    setSampleError(null);
    setSampleLoading(false);
    setSelectedSample({ ...sample, fallback_image_url: sample.thumb_url });
  }, []);

  const focusOnPosition = useCallback(
    (
      x: number,
      y: number,
      z: number,
      clusterId: number | null,
      focusZoom = CLUSTER_FOCUS_ZOOM,
    ) => {
      const controls = controlsRef.current;
      if (!controls || !sceneTransform) return;

      setSelectedClusterId(clusterId);
      const direction = controls.object.position
        .clone()
        .sub(controls.target)
        .normalize();
      controls.target.set(
        (x - sceneTransform.center[0]) * sceneTransform.scale,
        (y - sceneTransform.center[1]) * sceneTransform.scale,
        (z - sceneTransform.center[2]) * sceneTransform.scale,
      );
      controls.object.position
        .copy(controls.target)
        .addScaledVector(direction, zoomToDistance(focusZoom));
      controls.update();
      setZoom(focusZoom);
    },
    [sceneTransform],
  );

  useEffect(() => {
    if (!points || uploadedSamples.length === 0) return;
    const sample = uploadedSamples[uploadedSamples.length - 1];
    if (!sample || sample.id === lastFocusedUploadId.current) return;

    lastFocusedUploadId.current = sample.id;
    const nearestClusterId = findNearestClusterId(
      points,
      sample.x,
      sample.y,
      sample.z,
    );
    focusOnPosition(sample.x, sample.y, sample.z, nearestClusterId);
  }, [focusOnPosition, points, uploadedSamples]);

  const handleCoordinateSearch = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!points) return;

    const { x, y, z } = coordinateQuery;
    const targetX = parseCoordinateInput(x);
    const targetY = parseCoordinateInput(y);
    const targetZ = parseCoordinateInput(z);
    if (
      !Number.isFinite(targetX) ||
      !Number.isFinite(targetY) ||
      !Number.isFinite(targetZ)
    ) {
      setCoordinateSearchError("Wpisz poprawne wartości dla X, Y i Z.");
      setCoordinateSearchResult(null);
      return;
    }

    let nearestIndex = -1;
    let nearestDistance = Infinity;
    points.forEach((point, index) => {
      const distance =
        (point.x - targetX) ** 2 +
        (point.y - targetY) ** 2 +
        (point.z - targetZ) ** 2;
      if (distance < nearestDistance) {
        nearestDistance = distance;
        nearestIndex = index;
      }
    });

    const nearestPoint = points[nearestIndex];
    if (!nearestPoint) {
      setCoordinateSearchError("Nie znaleziono kadru w danych.");
      setCoordinateSearchResult(null);
      return;
    }

    setCoordinateSearchError(null);
    setCoordinateSearchResult(
      `Najbliżej: klaster ${nearestPoint.cluster}, X ${coordinateFormatter.format(nearestPoint.x)}, Y ${coordinateFormatter.format(nearestPoint.y)}, Z ${coordinateFormatter.format(nearestPoint.z)}.`,
    );
    setFocusedPointIndex(nearestIndex);
    focusOnPosition(
      nearestPoint.x,
      nearestPoint.y,
      nearestPoint.z,
      nearestPoint.cluster,
      COORDINATE_SEARCH_ZOOM,
    );
  };

  const closeSamplePreview = () => {
    setSelectedSample(null);
    setPreviewUsesThumbnail(false);
    setPreviewImageError(false);
    setSampleError(null);
    setSampleLoading(false);
  };

  const handleStatsChange = useCallback((stats: PointCloudStats) => {
    setPointStats(stats);
  }, []);

  const handleControlsChange = () => {
    const controls = controlsRef.current;
    if (controls) {
      const nextZoom = distanceToZoom(
        controls.object.position.distanceTo(controls.target),
      );
      setZoom(nextZoom);
      if (nextZoom < CLUSTER_DETAIL_ZOOM) {
        setSelectedClusterId(null);
        setFocusedPointIndex(null);
      }
      const { x, y, z } = controls.object.position;
      setCameraPosition([x, y, z]);
    }
  };

  const handleZoomChange = (value: number) => {
    setZoom(value);
    if (value < CLUSTER_DETAIL_ZOOM) {
      setSelectedClusterId(null);
      setFocusedPointIndex(null);
    }

    const controls = controlsRef.current;
    if (!controls) return;

    const direction = controls.object.position
      .clone()
      .sub(controls.target)
      .normalize();
    controls.object.position
      .copy(controls.target)
      .addScaledVector(direction, zoomToDistance(value));
    controls.update();
  };

  const handleClusterSelect = useCallback((cluster: ClusterLocation) => {
    setFocusedPointIndex(null);
    focusOnPosition(cluster.x, cluster.y, cluster.z, cluster.id);
  }, [focusOnPosition]);

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const pointerX = event.clientX - bounds.left;
    const pointerY = event.clientY - bounds.top;

    setIsGizmoHovered(
      pointerX >= GIZMO_MARGIN - GIZMO_HOVER_RADIUS &&
        pointerX <= LEGEND_LEFT + LEGEND_WIDTH &&
        pointerY >= bounds.height - GIZMO_MARGIN - GIZMO_HOVER_RADIUS &&
        pointerY <= bounds.height - GIZMO_MARGIN + GIZMO_HOVER_RADIUS,
    );
  };

  const isClusterOverview = zoom < CLUSTER_DETAIL_ZOOM;
  const showClusterOverview =
    isClusterOverview || selectedClusterId === null;
  const formattedCaption = selectedSample ? formatCaption(selectedSample.caption) : null;

  return (
    <div
      className="scene-layer"
      onPointerMove={handlePointerMove}
      onPointerLeave={() => setIsGizmoHovered(false)}
    >
      {userSamplesError && (
        <p className="upload-error" role="alert">
          Nie udało się pobrać wcześniej dodanych zdjęć: {userSamplesError}
        </p>
      )}
      <form
        className="coordinate-search-panel"
        aria-label="Wyszukiwanie kadru po współrzędnych"
        onSubmit={handleCoordinateSearch}
      >
        <p className="coordinate-search-heading">
          Znajdź najbliższy kadr po współrzędnych {meta?.reducer_type.toUpperCase() ?? ""}
        </p>
        <div className="coordinate-search-fields">
          {(["x", "y", "z"] as const).map((axis) => (
            <label className="coordinate-search-field" key={axis}>
              <span>{axis.toUpperCase()}</span>
              <input
                id={axis === "x" ? "coordinate-x" : undefined}
                type="text"
                inputMode="decimal"
                autoComplete="off"
                spellCheck={false}
                value={coordinateQuery[axis]}
                disabled={!points}
                onChange={(event) => {
                  const value = event.currentTarget.value;
                  setCoordinateQuery((current) => ({
                    ...current,
                    [axis]: value,
                  }));
                  setCoordinateSearchError(null);
                  setCoordinateSearchResult(null);
                }}
              />
            </label>
          ))}
          <button
            className="coordinate-search-button"
            type="submit"
            disabled={!points}
          >
            Szukaj
          </button>
        </div>
        {coordinateSearchError && (
          <p className="upload-error" role="alert">
            {coordinateSearchError}
          </p>
        )}
        {coordinateSearchResult && (
          <p className="coordinate-search-result" role="status">
            {coordinateSearchResult}
          </p>
        )}
        {error && (
          <p className="coordinate-search-result upload-error" role="alert">
            {error}
          </p>
        )}
        {!error && !points && (
          <p className="coordinate-search-result" role="status">
            Pobieranie danych...
          </p>
        )}
      </form>

      <Canvas
        camera={{ position: [0, 0, 50], fov: 60, near: 0.05 }}
        dpr={[1, 1.5]}
        frameloop="demand"
      >
        <OrbitControls
          ref={controlsRef}
          makeDefault
          minDistance={MIN_DISTANCE}
          maxDistance={MAX_DISTANCE}
          zoomSpeed={1.25}
          onChange={handleControlsChange}
        />

        {points && clusters && meta && sceneTransform && (
          <PointCloud
            points={points}
            clusters={clusterLocations}
            userSamples={userSamples}
            meta={meta}
            sceneScale={sceneTransform.scale}
            sceneCenter={sceneTransform.center}
            cameraPosition={cameraPosition}
            isClusterOverview={showClusterOverview}
            selectedClusterId={showClusterOverview ? null : selectedClusterId}
            focusedPointIndex={focusedPointIndex}
            onStatsChange={handleStatsChange}
            onClusterSelect={handleClusterSelect}
            onPointSelect={handlePointSelect}
            onUserSampleSelect={handleUserSampleSelect}
          />
        )}

        <GizmoHelper
          alignment="bottom-left"
          margin={[GIZMO_MARGIN, GIZMO_MARGIN]}
        >
          <GizmoViewport
            scale={50}
            axisColors={["#a85b63", "#6f9b78", "#6686ad"]}
            axisScale={[0.8, 0.045, 0.045]}
            labels={["1", "2", "3"]}
            labelColor="#ffffff"
            font="24px system-ui, sans-serif"
            axisHeadScale={1}
          />
        </GizmoHelper>
      </Canvas>
      {showClusterOverview && clusterLocations.length > 0 && (
        <aside className="cluster-overview-list" aria-label="Wybór klastra">
          <div className="cluster-overview-list-heading">
            <h2>{clusterLocations.length} klastrów</h2>
            <p>Kliknij, aby przybliżyć</p>
          </div>
          <div className="cluster-overview-list-items">
            {clusterLocations.map((cluster) => (
              <button
                className="cluster-overview-list-item"
                key={cluster.id}
                type="button"
                onClick={(event) => {
                  event.stopPropagation();
                  handleClusterSelect(cluster);
                }}
              >
                <span
                  className="cluster-overview-list-swatch"
                  style={{ backgroundColor: cluster.color }}
                  aria-hidden="true"
                />
                <span>Klaster {cluster.id}</span>
                <strong>{cluster.count.toLocaleString("pl-PL")}</strong>
              </button>
            ))}
          </div>
          {userSamples.length > 0 && (
            <div className="user-sample-list">
              <h3>Dodane zdjęcia ({userSamples.length})</h3>
              <div className="user-sample-list-items">
                {userSamples.map((sample, index) => (
                  <button
                    className="cluster-overview-list-item"
                    key={sample.id}
                    type="button"
                    onClick={(event) => {
                      event.stopPropagation();
                      setFocusedPointIndex(null);
                      const nearestClusterId = points
                        ? findNearestClusterId(
                            points,
                            sample.x,
                            sample.y,
                            sample.z,
                          )
                        : null;
                      focusOnPosition(
                        sample.x,
                        sample.y,
                        sample.z,
                        nearestClusterId,
                        COORDINATE_SEARCH_ZOOM,
                      );
                    }}
                  >
                    {sample.category || `Zdjęcie ${index + 1}`} · pokaż na mapie
                  </button>
                ))}
              </div>
            </div>
          )}
        </aside>
      )}
      <section className="scene-hud" aria-label="Informacje o widocznym kadrze">
        <h2 className="scene-hud-heading">
          {showClusterOverview
            ? isClusterOverview
              ? "Przegląd klastrów"
              : "Wybierz klaster"
            : `Klaster ${selectedClusterId}`}
        </h2>
        <div className="scene-hud-range scene-hud-range-x">
          <span>{meta?.reducer_type.toUpperCase() ?? "Oś"} 1</span>
          <output>
            {formatRange(pointStats?.visibleBounds?.minX, pointStats?.visibleBounds?.maxX)}
          </output>
        </div>
        <div className="scene-hud-range scene-hud-range-y">
          <span>{meta?.reducer_type.toUpperCase() ?? "Oś"} 2</span>
          <output>
            {formatRange(pointStats?.visibleBounds?.minY, pointStats?.visibleBounds?.maxY)}
          </output>
        </div>
        <div className="scene-hud-range scene-hud-range-z">
          <span>{meta?.reducer_type.toUpperCase() ?? "Oś"} 3</span>
          <output>
            {formatRange(pointStats?.visibleBounds?.minZ, pointStats?.visibleBounds?.maxZ)}
          </output>
        </div>
        <div className="scene-hud-count">
          {showClusterOverview
            ? `${clusters?.length.toLocaleString("pl-PL") ?? "—"} klastrów · ${points?.length.toLocaleString("pl-PL") ?? "—"} kadrów`
            : `Widoczne: ${pointStats?.visibleCount.toLocaleString("pl-PL") ?? "—"} / ${pointStats?.totalCount.toLocaleString("pl-PL") ?? "—"} kadrów`}
        </div>
        {meta && (
          <details className="scene-meta">
            <summary>Informacje o danych</summary>
            <p>Redukcja: {meta.reducer_type.toUpperCase()}</p>
            <p>Atlasy: {meta.atlas_count} · siatka {meta.atlas_grid_size} × {meta.atlas_grid_size} · kafelek {meta.atlas_tile_size} px</p>
            {meta.pca_explained_variance && (
              <p>Wariancja PCA: {meta.pca_explained_variance.map((value) => `${(value * 100).toFixed(2)}%`).join(" · ")}</p>
            )}
            {meta.silhouette_3d != null && (
              <p>Silhouette 3D: {coordinateFormatter.format(meta.silhouette_3d)}</p>
            )}
          </details>
        )}
      </section>
      <div
        className={`orientation-legend${isGizmoHovered ? " orientation-legend-visible" : ""}`}
        aria-label="Legenda osi"
        aria-hidden={!isGizmoHovered}
      >
        <span className="orientation-legend-item orientation-legend-item-x">
          {meta?.reducer_type.toUpperCase() ?? "Oś"} 1
        </span>
        <span className="orientation-legend-item orientation-legend-item-y">
          {meta?.reducer_type.toUpperCase() ?? "Oś"} 2
        </span>
        <span className="orientation-legend-item orientation-legend-item-z">
          {meta?.reducer_type.toUpperCase() ?? "Oś"} 3
        </span>
      </div>
      <ZoomControl value={zoom} onChange={handleZoomChange} />
      {(sampleLoading || sampleError || selectedSample) && (
        <div className="modal-backdrop" onClick={closeSamplePreview}>
          <section
            className="modal-panel sample-preview-panel"
            role="dialog"
            aria-modal="true"
            aria-labelledby="sample-preview-title"
            onClick={(event) => event.stopPropagation()}
          >
            <p className="modal-eyebrow">Podgląd kadru</p>
            <h2 className="modal-title" id="sample-preview-title">
              {sampleLoading
                ? "Ładowanie..."
                : sampleError
                  ? "Błąd"
                  : selectedSample?.category || "Kadr"}
            </h2>
            {sampleError && <p className="modal-description">{sampleError}</p>}
            {selectedSample && (
              <>
                <p className="sample-preview-coordinates">
                  Współrzędne {meta?.reducer_type.toUpperCase()}: X{" "}
                  {coordinateFormatter.format(selectedSample.x)} · Y{" "}
                  {coordinateFormatter.format(selectedSample.y)} · Z{" "}
                  {coordinateFormatter.format(selectedSample.z)}
                  {selectedSample.cluster !== undefined &&
                    ` · klaster ${selectedSample.cluster}`}
                </p>
                {selectedSample.idx !== undefined && (
                  <p className="sample-preview-coordinates">
                    Indeks: {selectedSample.idx} · ID próbki: {selectedSample.sample_idx}
                    {selectedSample.video_id && ` · ID wideo: ${selectedSample.video_id}`}
                    {selectedSample.image_path && ` · Plik: ${selectedSample.image_path}`}
                    {selectedSample.atlas_id !== undefined &&
                      ` · Atlas: ${selectedSample.atlas_id} · Kafelek: ${selectedSample.tile_index}`}
                  </p>
                )}
                {selectedSample.id && (
                  <p className="sample-preview-coordinates">
                    ID: {selectedSample.id} · Dodano: {selectedSample.created_at}
                  </p>
                )}
                {!previewImageError && <img
                  className="sample-preview-image"
                  src={`${API_BASE_URL}${previewUsesThumbnail && selectedSample.fallback_image_url ? selectedSample.fallback_image_url : selectedSample.image_url}`}
                  alt={selectedSample.caption || "Podgląd kadru"}
                  onError={() => {
                    if (
                      !previewUsesThumbnail &&
                      selectedSample.fallback_image_url
                    ) {
                      setPreviewUsesThumbnail(true);
                    } else {
                      setPreviewImageError(true);
                    }
                  }}
                />}
                {previewImageError && (
                  <p className="upload-error" role="alert">
                    Nie udało się załadować obrazu.
                  </p>
                )}
                {previewUsesThumbnail && !previewImageError && (
                  <p className="modal-description">
                    Oryginalny plik nie jest dostępny; pokazano miniaturę zdjęcia.
                  </p>
                )}
                {formattedCaption?.summary && (
                  <p className="modal-description">{formattedCaption.summary}</p>
                )}
                {formattedCaption?.details && (
                  <details>
                    <summary>Pełny opis kadru</summary>
                    <pre className="sample-preview-details">{formattedCaption.details}</pre>
                  </details>
                )}
              </>
            )}
            <div className="modal-footer">
              <button className="modal-close-button" onClick={closeSamplePreview}>
                Zamknij
              </button>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
