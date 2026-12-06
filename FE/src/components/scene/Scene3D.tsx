import {
  useCallback,
  useMemo,
  useRef,
  useState,
  useEffect,
  type ComponentRef,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { Canvas } from "@react-three/fiber";
import { GizmoHelper, GizmoViewport, OrbitControls } from "@react-three/drei";
import { PointCloud, type PointCloudStats } from "./PointCloud";
import { ZoomControl } from "../ui/ZoomControl";
import {
  API_BASE_URL,
  loadUserSamples,
  loadPoints,
  loadSample,
  type Point,
  type SampleDetail,
  type UserSample,
} from "../../api";

const MIN_DISTANCE = 12;
const MAX_DISTANCE = 200;
const GIZMO_MARGIN = 88;
const GIZMO_HOVER_RADIUS = 64;
const LEGEND_LEFT = 156;
const LEGEND_WIDTH = 120;
const coordinateFormatter = new Intl.NumberFormat("pl-PL", {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});


function formatRange(min: number | undefined, max: number | undefined) {
  if (min === undefined || max === undefined) return "[—, —]";
  return `[${coordinateFormatter.format(min)}, ${coordinateFormatter.format(max)}]`;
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

type Scene3DProps = {
  uploadedSamples: UserSample[];
};

type PreviewSample = Pick<SampleDetail, "image_url" | "category" | "caption">;

export function Scene3D({ uploadedSamples }: Scene3DProps) {
  const [points, setPoints] = useState<Point[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedSample, setSelectedSample] = useState<PreviewSample | null>(null);
  const [sampleLoading, setSampleLoading] = useState(false);
  const [sampleError, setSampleError] = useState<string | null>(null);
  const [savedUserSamples, setSavedUserSamples] = useState<UserSample[]>([]);
  const [userSamplesError, setUserSamplesError] = useState<string | null>(null);

  useEffect(() => {
    loadPoints()
      .then(setPoints)
      .catch((err: unknown) =>
        setError(err instanceof Error ? err.message : "Błąd pobierania danych"),
      );
  }, []);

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

  const handlePointSelect = useCallback(async (idx: number) => {
    setSelectedSample(null);
    setSampleError(null);
    setSampleLoading(true);

    try {
      setSelectedSample(await loadSample(idx));
    } catch (err) {
      setSampleError(
        err instanceof Error ? err.message : "Nie udało się pobrać szczegółów kadru",
      );
    } finally {
      setSampleLoading(false);
    }
  }, []);

  const handleUserSampleSelect = useCallback((sample: UserSample) => {
    setSampleError(null);
    setSampleLoading(false);
    setSelectedSample(sample);
  }, []);

  const closeSamplePreview = () => {
    setSelectedSample(null);
    setSampleError(null);
    setSampleLoading(false);
  };

  const controlsRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const [zoom, setZoom] = useState(distanceToZoom(50));
  const [cameraPosition, setCameraPosition] = useState<[number, number, number]>([
    0, 0, 50,
  ]);
  const [isGizmoHovered, setIsGizmoHovered] = useState(false);
  const [pointStats, setPointStats] = useState<PointCloudStats | null>(null);

  const handleStatsChange = useCallback((stats: PointCloudStats) => {
    setPointStats(stats);
  }, []);

  const handleControlsChange = () => {
    const controls = controlsRef.current;
    if (controls) {
      setZoom(distanceToZoom(controls.object.position.distanceTo(controls.target)));
      const { x, y, z } = controls.object.position;
      setCameraPosition([x, y, z]);
    }
  };

  const handleZoomChange = (value: number) => {
    setZoom(value);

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

  return (
    <div
      className="scene-layer"
      onPointerMove={handlePointerMove}
      onPointerLeave={() => setIsGizmoHovered(false)}
    >
      {error ? (
        <p>{error}</p>
      ) : (
        <p>{points ? `Pobrano ${points.length} punktów` : "Pobieranie punktów..."}</p>
      )}
      {userSamplesError && (
        <p className="upload-error" role="alert">
          Nie udało się pobrać wcześniej dodanych zdjęć: {userSamplesError}
        </p>
      )}

      <Canvas
        camera={{ position: [0, 0, 50], fov: 60 }}
        dpr={[1, 1.5]}
        frameloop="demand"
      >
        <OrbitControls
          ref={controlsRef}
          makeDefault
          minDistance={MIN_DISTANCE}
          maxDistance={MAX_DISTANCE}
          onChange={handleControlsChange}
        />

        {points && (
          <PointCloud
            points={points}
            userSamples={userSamples}
            cameraPosition={cameraPosition}
            onStatsChange={handleStatsChange}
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
      <section className="scene-hud" aria-label="Informacje o widocznym kadrze">
        <h2 className="scene-hud-heading">Widoczny kadr</h2>
        <div className="scene-hud-range scene-hud-range-x">
          <span>UMAP 1</span>
          <output>
            {formatRange(pointStats?.visibleBounds?.minX, pointStats?.visibleBounds?.maxX)}
          </output>
        </div>
        <div className="scene-hud-range scene-hud-range-y">
          <span>UMAP 2</span>
          <output>
            {formatRange(pointStats?.visibleBounds?.minY, pointStats?.visibleBounds?.maxY)}
          </output>
        </div>
        <div className="scene-hud-range scene-hud-range-z">
          <span>UMAP 3</span>
          <output>
            {formatRange(pointStats?.visibleBounds?.minZ, pointStats?.visibleBounds?.maxZ)}
          </output>
        </div>
        <div className="scene-hud-count">
          Widoczne: {pointStats?.visibleCount.toLocaleString("pl-PL") ?? "—"} /{" "}
          {pointStats?.totalCount.toLocaleString("pl-PL") ?? "—"} kadrów
        </div>
      </section>
      <div
        className={`orientation-legend${isGizmoHovered ? " orientation-legend-visible" : ""}`}
        aria-label="Legenda osi"
        aria-hidden={!isGizmoHovered}
      >
        <span className="orientation-legend-item orientation-legend-item-x">
          UMAP 1
        </span>
        <span className="orientation-legend-item orientation-legend-item-y">
          UMAP 2
        </span>
        <span className="orientation-legend-item orientation-legend-item-z">
          UMAP 3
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
                {selectedSample.caption && (
                  <p className="modal-description">{selectedSample.caption}</p>
                )}
                <img
                  className="sample-preview-image"
                  src={`${API_BASE_URL}${selectedSample.image_url}`}
                  alt={selectedSample.caption || "Podgląd kadru"}
                />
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
