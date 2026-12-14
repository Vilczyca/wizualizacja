import { Suspense, useEffect, useMemo, useRef } from "react";
import { useFrame, useLoader } from "@react-three/fiber";
import {
  Box3,
  BufferAttribute,
  BufferGeometry,
  LinearFilter,
  Matrix4,
  ShaderMaterial,
  SRGBColorSpace,
  SpriteMaterial,
  TextureLoader,
} from "three";
import { BoundingBox, type PointCloudBounds } from "./BoundingBox";
import {
  API_BASE_URL,
  type ClusterLocation,
  type Point,
  type UserSample,
} from "../../api";

const STATS_UPDATE_INTERVAL = 0.1;
const ATLAS_GRID_SIZE = 32;
const ATLAS_TILE_SIZE = 16;

interface AtlasPointGroup {
  clusterId: number;
  pageIndex: number;
  positions: Float32Array;
  tileIndices: Float32Array;
  focusScales: Float32Array;
  pointIndices: number[];
}

const vertexShader = `
  attribute float tileIndex;
  attribute float focusScale;
  uniform float pointSize;
  varying float vTileIndex;

  void main() {
    vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * viewPosition;
    gl_PointSize = pointSize * mix(1.0, 3.5, focusScale) * (300.0 / max(1.0, -viewPosition.z));
    vTileIndex = tileIndex;
  }
`;

const fragmentShader = `
  uniform sampler2D atlas;
  uniform float atlasGridSize;
  uniform float atlasTileSize;
  varying float vTileIndex;

  void main() {
    float column = mod(vTileIndex, atlasGridSize);
    float row = floor(vTileIndex / atlasGridSize);
    float inset = 0.5 / atlasTileSize;
    vec2 tileUv = mix(vec2(inset), vec2(1.0 - inset), gl_PointCoord);
    vec2 atlasUv = vec2(
      (column + tileUv.x) / atlasGridSize,
      1.0 - (row + tileUv.y) / atlasGridSize
    );

    gl_FragColor = texture2D(atlas, atlasUv);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export interface PointCloudStats {
  visibleCount: number;
  totalCount: number;
  visibleBounds: PointCloudBounds | null;
}

interface PointCloudProps {
  points: Point[];
  clusters: ClusterLocation[];
  userSamples: UserSample[];
  cameraPosition: [number, number, number];
  isClusterOverview: boolean;
  selectedClusterId: number | null;
  focusedPointIndex: number | null;
  onStatsChange: (stats: PointCloudStats) => void;
  onClusterSelect: (cluster: ClusterLocation) => void;
  onPointSelect: (idx: number) => void;
  onUserSampleSelect: (sample: UserSample) => void;
}

function getVisiblePointStats(
  positions: Float32Array,
  viewProjection: Matrix4,
): PointCloudStats {
  const matrix = viewProjection.elements;
  let visibleCount = 0;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;

  for (let index = 0; index < positions.length; index += 3) {
    const x = positions[index];
    const y = positions[index + 1];
    const z = positions[index + 2];
    const clipX = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
    const clipY = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
    const clipZ = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14];
    const clipW = matrix[3] * x + matrix[7] * y + matrix[11] * z + matrix[15];

    if (
      clipW <= 0 ||
      clipX < -clipW ||
      clipX > clipW ||
      clipY < -clipW ||
      clipY > clipW ||
      clipZ < -clipW ||
      clipZ > clipW
    ) {
      continue;
    }

    visibleCount++;
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
    minZ = Math.min(minZ, z);
    maxZ = Math.max(maxZ, z);
  }

  return {
    visibleCount,
    totalCount: positions.length / 3,
    visibleBounds:
      visibleCount === 0
        ? null
        : { minX, maxX, minY, maxY, minZ, maxZ },
  };
}

function AtlasPoints({
  group,
  onPointSelect,
}: {
  group: AtlasPointGroup;
  onPointSelect: (idx: number) => void;
}) {
  const sourceTexture = useLoader(
    TextureLoader,
    `${API_BASE_URL}/api/cluster-atlases/cluster_${group.clusterId}_atlas_${group.pageIndex}.webp`,
  );

  const texture = useMemo(() => {
    const texture = sourceTexture.clone();
    texture.colorSpace = SRGBColorSpace;
    texture.minFilter = LinearFilter;
    texture.magFilter = LinearFilter;
    texture.generateMipmaps = false;
    texture.needsUpdate = true;
    return texture;
  }, [sourceTexture]);

  const geometry = useMemo(() => {
    const geometry = new BufferGeometry();
    geometry.setAttribute("position", new BufferAttribute(group.positions, 3));
    geometry.setAttribute("tileIndex", new BufferAttribute(group.tileIndices, 1));
    geometry.setAttribute("focusScale", new BufferAttribute(group.focusScales, 1));
    geometry.computeBoundingSphere();
    return geometry;
  }, [group]);

  const material = useMemo(
    () =>
      new ShaderMaterial({
        uniforms: {
          atlas: { value: texture },
          atlasGridSize: { value: ATLAS_GRID_SIZE },
          atlasTileSize: { value: ATLAS_TILE_SIZE },
          pointSize: { value: 0.5 },
        },
        vertexShader,
        fragmentShader,
      }),
    [texture],
  );

  return (
    <points
      geometry={geometry}
      material={material}
      onClick={(event) => {
        event.stopPropagation();
        const groupIndex = event.index;
        if (groupIndex !== undefined) {
          const pointIndex = group.pointIndices[groupIndex];
          if (pointIndex !== undefined) onPointSelect(pointIndex);
        }
      }}
    />
  );
}

function ClusterMarker({
  cluster,
  onSelect,
}: {
  cluster: ClusterLocation;
  onSelect: (cluster: ClusterLocation) => void;
}) {
  return (
    <mesh
      position={[cluster.x, cluster.y, cluster.z]}
      onClick={(event) => {
        event.stopPropagation();
        onSelect(cluster);
      }}
    >
      <sphereGeometry args={[0.55, 16, 16]} />
      <meshBasicMaterial color={cluster.color} />
    </mesh>
  );
}

function UserSampleMarker({
  sample,
  onSelect,
}: {
  sample: UserSample;
  onSelect: (sample: UserSample) => void;
}) {
  const sourceTexture = useLoader(
    TextureLoader,
    `${API_BASE_URL}${sample.thumb_url}`,
  );
  const texture = useMemo(() => {
    const clonedTexture = sourceTexture.clone();
    clonedTexture.colorSpace = SRGBColorSpace;
    clonedTexture.minFilter = LinearFilter;
    clonedTexture.magFilter = LinearFilter;
    clonedTexture.needsUpdate = true;
    return clonedTexture;
  }, [sourceTexture]);

  const material = useMemo(
    () =>
      new SpriteMaterial({
        map: texture,
        transparent: true,
        alphaTest: 0.05,
        depthWrite: false,
      }),
    [texture],
  );

  return (
    <sprite
      position={[sample.x, sample.y, sample.z]}
      scale={[0.7, 0.7, 1]}
      material={material}
      onClick={(event) => {
        event.stopPropagation();
        onSelect(sample);
      }}
    />
  );
}

export function PointCloud({
  points,
  clusters,
  userSamples,
  cameraPosition,
  isClusterOverview,
  selectedClusterId,
  focusedPointIndex,
  onStatsChange,
  onClusterSelect,
  onPointSelect,
  onUserSampleSelect,
}: PointCloudProps) {
  const { positions, bounds, atlasGroups } = useMemo(() => {
    const selectedPointIndices =
      selectedClusterId === null
        ? []
        : points.flatMap((point, index) =>
            point.cluster === selectedClusterId ? [index] : [],
          );
    const displayPointCount = isClusterOverview
      ? clusters.length
      : selectedPointIndices.length;
    const positions = new Float32Array((displayPointCount + userSamples.length) * 3);
    const groups = new Map<
      string,
      {
        clusterId: number;
        pageIndex: number;
        positions: number[];
        tileIndices: number[];
        focusScales: number[];
        pointIndices: number[];
      }
    >();
    const clusterTileCounts = new Map<number, number>();

    for (let displayIndex = 0; displayIndex < displayPointCount; displayIndex++) {
      if (isClusterOverview) {
        const cluster = clusters[displayIndex];
        positions[displayIndex * 3] = cluster.x;
        positions[displayIndex * 3 + 1] = cluster.y;
        positions[displayIndex * 3 + 2] = cluster.z;
        continue;
      }

      const pointIndex = selectedPointIndices[displayIndex];
      if (pointIndex === undefined) continue;
      const point = points[pointIndex];
      positions[displayIndex * 3] = point.x;
      positions[displayIndex * 3 + 1] = point.y;
      positions[displayIndex * 3 + 2] = point.z;

      if (
        isClusterOverview ||
        point.atlas_id < 0 ||
        point.tile_index < 0
      ) {
        continue;
      }

      const clusterTileIndex = clusterTileCounts.get(point.cluster) ?? 0;
      clusterTileCounts.set(point.cluster, clusterTileIndex + 1);
      const pageIndex = Math.floor(clusterTileIndex / (ATLAS_GRID_SIZE * ATLAS_GRID_SIZE));
      const tileIndex = clusterTileIndex % (ATLAS_GRID_SIZE * ATLAS_GRID_SIZE);
      const groupKey = `${point.cluster}:${pageIndex}`;
      let group = groups.get(groupKey);
      if (!group) {
        group = {
          clusterId: point.cluster,
          pageIndex,
          positions: [],
          tileIndices: [],
          focusScales: [],
          pointIndices: [],
        };
        groups.set(groupKey, group);
      }

      group.positions.push(point.x, point.y, point.z);
      group.tileIndices.push(tileIndex);
      group.focusScales.push(pointIndex === focusedPointIndex ? 1 : 0);
      group.pointIndices.push(pointIndex);
    }

    userSamples.forEach((sample, index) => {
      const positionIndex = (displayPointCount + index) * 3;
      positions[positionIndex] = sample.x;
      positions[positionIndex + 1] = sample.y;
      positions[positionIndex + 2] = sample.z;
    });

    const box = new Box3().setFromBufferAttribute(new BufferAttribute(positions, 3));

    return {
      positions,
      bounds: {
        minX: box.min.x,
        maxX: box.max.x,
        minY: box.min.y,
        maxY: box.max.y,
        minZ: box.min.z,
        maxZ: box.max.z,
      } satisfies PointCloudBounds,
      atlasGroups: Array.from(groups.values(), (group) => ({
        clusterId: group.clusterId,
        pageIndex: group.pageIndex,
        positions: new Float32Array(group.positions),
        tileIndices: new Float32Array(group.tileIndices),
        focusScales: new Float32Array(group.focusScales),
        pointIndices: group.pointIndices,
      })),
    };
  }, [
    clusters,
    focusedPointIndex,
    isClusterOverview,
    points,
    selectedClusterId,
    userSamples,
  ]);

  const viewProjection = useMemo(() => new Matrix4(), []);
  const lastViewProjection = useRef(new Matrix4());
  const hasScanned = useRef(false);
  const lastScanTime = useRef(-Infinity);

  useEffect(() => {
    hasScanned.current = false;
  }, [positions]);

  useFrame(({ camera, clock }) => {
    if (clock.elapsedTime - lastScanTime.current < STATS_UPDATE_INTERVAL) return;
    lastScanTime.current = clock.elapsedTime;

    camera.updateMatrixWorld();
    viewProjection.multiplyMatrices(
      camera.projectionMatrix,
      camera.matrixWorldInverse,
    );

    if (hasScanned.current && viewProjection.equals(lastViewProjection.current)) {
      return;
    }

    lastViewProjection.current.copy(viewProjection);
    hasScanned.current = true;
    onStatsChange(getVisiblePointStats(positions, viewProjection));
  });

  return (
    <group>
      {isClusterOverview
        ? clusters.map((cluster) => (
            <ClusterMarker
              key={cluster.id}
              cluster={cluster}
              onSelect={onClusterSelect}
            />
          ))
        : atlasGroups.map((group) => (
            <Suspense key={`${group.clusterId}:${group.pageIndex}`} fallback={null}>
              <AtlasPoints group={group} onPointSelect={onPointSelect} />
            </Suspense>
          ))}
      {userSamples.map((sample) => (
        <Suspense key={sample.id} fallback={null}>
          <UserSampleMarker sample={sample} onSelect={onUserSampleSelect} />
        </Suspense>
      ))}
      <BoundingBox bounds={bounds} cameraPosition={cameraPosition} />
    </group>
  );
}