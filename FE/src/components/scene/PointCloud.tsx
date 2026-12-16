import { Suspense, useEffect, useMemo, useRef } from "react";
import { useFrame, useLoader, useThree } from "@react-three/fiber";
import {
  Box3,
  BufferAttribute,
  BufferGeometry,
  LinearFilter,
  Matrix4,
  Points,
  ShaderMaterial,
  SRGBColorSpace,
  TextureLoader,
  Vector3,
} from "three";
import { BoundingBox, type PointCloudBounds } from "./BoundingBox";
import {
  API_BASE_URL,
  type ClusterLocation,
  type DatasetMeta,
  type Point,
  type UserSample,
} from "../../api";

const STATS_UPDATE_INTERVAL = 0.1;
const POINT_SIZE = 0.5;
interface AtlasPointGroup {
  atlasId: number;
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

const userSampleVertexShader = `
  uniform float pointSize;

  void main() {
    vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * viewPosition;
    gl_PointSize = pointSize * (300.0 / max(1.0, -viewPosition.z));
  }
`;

const userSampleFragmentShader = `
  uniform sampler2D map;

  void main() {
    vec2 uv = vec2(gl_PointCoord.x, 1.0 - gl_PointCoord.y);
    gl_FragColor = texture2D(map, uv);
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
  meta: DatasetMeta;
  sceneScale: number;
  sceneCenter: [number, number, number];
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
  meta,
}: {
  group: AtlasPointGroup;
  meta: DatasetMeta;
}) {
  const sourceTexture = useLoader(
    TextureLoader,
    `${API_BASE_URL}/api/atlases/atlas_${String(group.atlasId).padStart(4, "0")}.webp`,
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
          atlasGridSize: { value: meta.atlas_grid_size },
          atlasTileSize: { value: meta.atlas_tile_size },
          pointSize: { value: POINT_SIZE },
        },
        vertexShader,
        fragmentShader,
      }),
    [meta.atlas_grid_size, meta.atlas_tile_size, texture],
  );

  return (
    <points
      geometry={geometry}
      material={material}
      userData={{ pointIndices: group.pointIndices }}
    />
  );
}

function ClusterMarker({
  cluster,
  sceneScale,
  sceneCenter,
  onSelect,
}: {
  cluster: ClusterLocation;
  sceneScale: number;
  sceneCenter: [number, number, number];
  onSelect: (cluster: ClusterLocation) => void;
}) {
  return (
    <mesh
      position={[
        (cluster.x - sceneCenter[0]) * sceneScale,
        (cluster.y - sceneCenter[1]) * sceneScale,
        (cluster.z - sceneCenter[2]) * sceneScale,
      ]}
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
  sceneScale,
  sceneCenter,
}: {
  sample: UserSample;
  sceneScale: number;
  sceneCenter: [number, number, number];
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
    clonedTexture.generateMipmaps = false;
    clonedTexture.needsUpdate = true;
    return clonedTexture;
  }, [sourceTexture]);

  const posX = (sample.x - sceneCenter[0]) * sceneScale;
  const posY = (sample.y - sceneCenter[1]) * sceneScale;
  const posZ = (sample.z - sceneCenter[2]) * sceneScale;

  const geometry = useMemo(() => {
    const nextGeometry = new BufferGeometry();
    nextGeometry.setAttribute(
      "position",
      new BufferAttribute(new Float32Array([posX, posY, posZ]), 3),
    );
    nextGeometry.computeBoundingSphere();
    return nextGeometry;
  }, [posX, posY, posZ]);

  const material = useMemo(
    () =>
      new ShaderMaterial({
        uniforms: {
          map: { value: texture },
          pointSize: { value: POINT_SIZE },
        },
        vertexShader: userSampleVertexShader,
        fragmentShader: userSampleFragmentShader,
      }),
    [texture],
  );

  useEffect(() => {
    return () => {
      geometry.dispose();
      material.dispose();
      texture.dispose();
    };
  }, [geometry, material, texture]);

  return (
    <points
      geometry={geometry}
      material={material}
      userData={{ userSample: sample }}
    />
  );
}

export function PointCloud({
  points,
  clusters,
  userSamples,
  meta,
  sceneScale,
  sceneCenter,
  cameraPosition,
  isClusterOverview,
  selectedClusterId,
  focusedPointIndex,
  onStatsChange,
  onClusterSelect,
  onPointSelect,
  onUserSampleSelect,
}: PointCloudProps) {
  const { width, height } = useThree((state) => state.size);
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
    const positions = new Float32Array(displayPointCount * 3);
    const groups = new Map<
      string,
      {
        atlasId: number;
        positions: number[];
        tileIndices: number[];
        focusScales: number[];
        pointIndices: number[];
      }
    >();
    for (let displayIndex = 0; displayIndex < displayPointCount; displayIndex++) {
      if (isClusterOverview) {
        const cluster = clusters[displayIndex];
        positions[displayIndex * 3] = (cluster.x - sceneCenter[0]) * sceneScale;
        positions[displayIndex * 3 + 1] = (cluster.y - sceneCenter[1]) * sceneScale;
        positions[displayIndex * 3 + 2] = (cluster.z - sceneCenter[2]) * sceneScale;
        continue;
      }

      const pointIndex = selectedPointIndices[displayIndex];
      if (pointIndex === undefined) continue;
      const point = points[pointIndex];
      positions[displayIndex * 3] = (point.x - sceneCenter[0]) * sceneScale;
      positions[displayIndex * 3 + 1] = (point.y - sceneCenter[1]) * sceneScale;
      positions[displayIndex * 3 + 2] = (point.z - sceneCenter[2]) * sceneScale;

      if (
        isClusterOverview ||
        point.atlas_id < 0 ||
        point.tile_index < 0
      ) {
        continue;
      }

      const groupKey = String(point.atlas_id);
      let group = groups.get(groupKey);
      if (!group) {
        group = {
          atlasId: point.atlas_id,
          positions: [],
          tileIndices: [],
          focusScales: [],
          pointIndices: [],
        };
        groups.set(groupKey, group);
      }

      group.positions.push(
        positions[displayIndex * 3],
        positions[displayIndex * 3 + 1],
        positions[displayIndex * 3 + 2],
      );
      group.tileIndices.push(point.tile_index);
      group.focusScales.push(pointIndex === focusedPointIndex ? 1 : 0);
      group.pointIndices.push(pointIndex);
    }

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
        atlasId: group.atlasId,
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
    sceneCenter,
    sceneScale,
    selectedClusterId,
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
    const stats = getVisiblePointStats(positions, viewProjection);
    if (stats.visibleBounds) {
      stats.visibleBounds = {
        minX: stats.visibleBounds.minX / sceneScale + sceneCenter[0],
        maxX: stats.visibleBounds.maxX / sceneScale + sceneCenter[0],
        minY: stats.visibleBounds.minY / sceneScale + sceneCenter[1],
        maxY: stats.visibleBounds.maxY / sceneScale + sceneCenter[1],
        minZ: stats.visibleBounds.minZ / sceneScale + sceneCenter[2],
        maxZ: stats.visibleBounds.maxZ / sceneScale + sceneCenter[2],
      };
    }
    onStatsChange(stats);
  });

  const visibleUserSamples = useMemo(() => {
    if (isClusterOverview || selectedClusterId === null || userSamples.length === 0) {
      return [];
    }
    return userSamples.filter((sample) => {
      let nearestClusterId: number | null = null;
      let nearestDistance = Infinity;
      for (let i = 0; i < points.length; i++) {
        const point = points[i];
        const distance =
          (point.x - sample.x) ** 2 +
          (point.y - sample.y) ** 2 +
          (point.z - sample.z) ** 2;
        if (distance < nearestDistance) {
          nearestDistance = distance;
          nearestClusterId = point.cluster;
        }
      }
      return nearestClusterId === selectedClusterId;
    });
  }, [isClusterOverview, points, selectedClusterId, userSamples]);

  return (
    <group
      onClick={(event) => {
        const projected = new Vector3();
        let closestDistance = Infinity;
        let closestTarget:
          | { type: "point"; index: number }
          | { type: "userSample"; sample: UserSample }
          | null = null;

        for (const intersection of event.intersections) {
          if (
            !(intersection.object instanceof Points) ||
            intersection.index === undefined
          ) {
            continue;
          }
          const position = intersection.object.geometry.getAttribute("position");
          if (!position) continue;

          const userSample: UserSample | undefined =
            intersection.object.userData.userSample;
          const pointIndices: number[] | undefined =
            intersection.object.userData.pointIndices;
          const pointIndex = pointIndices?.[intersection.index];
          if (!userSample && pointIndex === undefined) continue;

          projected
            .fromBufferAttribute(position, intersection.index)
            .applyMatrix4(intersection.object.matrixWorld)
            .project(event.camera);
          const dx = (projected.x - event.pointer.x) * width;
          const dy = (projected.y - event.pointer.y) * height;
          const distance = dx * dx + dy * dy;

          if (distance < closestDistance) {
            closestDistance = distance;
            closestTarget = userSample
              ? { type: "userSample", sample: userSample }
              : { type: "point", index: pointIndex! };
          }
        }

        if (!closestTarget) return;
        event.stopPropagation();
        if (closestTarget.type === "userSample") {
          onUserSampleSelect(closestTarget.sample);
        } else {
          onPointSelect(closestTarget.index);
        }
      }}
    >
      {isClusterOverview
        ? clusters.map((cluster) => (
            <ClusterMarker
              key={cluster.id}
              cluster={cluster}
              sceneScale={sceneScale}
              sceneCenter={sceneCenter}
              onSelect={onClusterSelect}
            />
          ))
        : atlasGroups.map((group) => (
            <Suspense key={group.atlasId} fallback={null}>
              <AtlasPoints group={group} meta={meta} />
            </Suspense>
          ))}
      {visibleUserSamples.map((sample) => (
        <Suspense key={sample.id} fallback={null}>
          <UserSampleMarker sample={sample} sceneScale={sceneScale} sceneCenter={sceneCenter} />
        </Suspense>
      ))}
      {positions.length > 0 && (
        <BoundingBox bounds={bounds} cameraPosition={cameraPosition} sceneScale={sceneScale} sceneCenter={sceneCenter} reducerType={meta.reducer_type} />
      )}
    </group>
  );
}