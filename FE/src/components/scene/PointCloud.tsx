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
import { API_BASE_URL, type Point, type UserSample } from "../../api";

const STATS_UPDATE_INTERVAL = 0.1;
const ATLAS_GRID_SIZE = 32;
const ATLAS_TILE_SIZE = 64;

interface AtlasPointGroup {
  atlasId: number;
  positions: Float32Array;
  tileIndices: Float32Array;
  pointIndices: number[];
}

const vertexShader = `
  attribute float tileIndex;
  uniform float pointSize;
  varying float vTileIndex;

  void main() {
    vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * viewPosition;
    gl_PointSize = pointSize * (300.0 / max(1.0, -viewPosition.z));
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
  userSamples: UserSample[];
  cameraPosition: [number, number, number];
  onStatsChange: (stats: PointCloudStats) => void;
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
  const filename = `atlas_${String(group.atlasId).padStart(4, "0")}.webp`;
  const sourceTexture = useLoader(
    TextureLoader,
    `${API_BASE_URL}/api/atlases/${filename}`,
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
  userSamples,
  cameraPosition,
  onStatsChange,
  onPointSelect,
  onUserSampleSelect,
}: PointCloudProps) {
  const { positions, bounds, atlasGroups } = useMemo(() => {
    const positions = new Float32Array((points.length + userSamples.length) * 3);
    const groups = new Map<
      number,
      { positions: number[]; tileIndices: number[]; pointIndices: number[] }
    >();

    points.forEach((point, i) => {
      positions[i * 3] = point.x;
      positions[i * 3 + 1] = point.y;
      positions[i * 3 + 2] = point.z;

      if (point.atlas_id < 0 || point.tile_index < 0) return;

      let group = groups.get(point.atlas_id);
      if (!group) {
        group = { positions: [], tileIndices: [], pointIndices: [] };
        groups.set(point.atlas_id, group);
      }

      group.positions.push(point.x, point.y, point.z);
      group.tileIndices.push(point.tile_index);
      group.pointIndices.push(i);
    });

    userSamples.forEach((sample, index) => {
      const positionIndex = (points.length + index) * 3;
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
      atlasGroups: Array.from(groups, ([atlasId, group]) => ({
        atlasId,
        positions: new Float32Array(group.positions),
        tileIndices: new Float32Array(group.tileIndices),
        pointIndices: group.pointIndices,
      })),
    };
  }, [points, userSamples]);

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
      {atlasGroups.map((group) => (
        <Suspense key={group.atlasId} fallback={null}>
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