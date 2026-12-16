import {
  CompressionType,
  compressionRegistry,
  tableFromIPC,
} from "apache-arrow";
import { decompress as decompressLz4 } from "lz4js";

compressionRegistry.set(CompressionType.LZ4_FRAME, { decode: decompressLz4 });

export const API_BASE_URL =
  import.meta.env.VITE_API_URL ||
  import.meta.env.VITE_API_BASE_URL ||
  "http://127.0.0.1:8000";

export type Point = {
  x: number;
  y: number;
  z: number;
  cluster: number;
  atlas_id: number;
  tile_index: number;
};

export type ClusterInfo = {
  id: number;
  color: string;
  count: number;
};

export type ClusterLocation = ClusterInfo & {
  x: number;
  y: number;
  z: number;
};

export type DatasetMeta = {
  total_points: number;
  atlas_grid_size: number;
  atlas_tile_size: number;
  atlas_count: number;
  clusters_count: number;
  bounds: { min: number[]; max: number[] };
  reducer_type: string;
  pca_explained_variance: number[] | null;
  silhouette_3d: number | null;
};

export type SampleDetail = {
  idx: number;
  sample_idx: string;
  image_path: string;
  video_id: string;
  image_url: string;
  category: string;
  caption: string;
  x: number;
  y: number;
  z: number;
  cluster: number;
  atlas_id: number;
  tile_index: number;
};

export type UserSample = {
  id: string;
  x: number;
  y: number;
  z: number;
  category: string;
  caption: string;
  image_url: string;
  thumb_url: string;
  created_at: string;
};

async function getApiError(response: Response): Promise<Error> {
  const bodyText = await response.text();
  if (bodyText) {
    try {
      const body: unknown = JSON.parse(bodyText);
      if (
        typeof body === "object" &&
        body !== null &&
        "detail" in body &&
        typeof body.detail === "string"
      ) {
        return new Error(body.detail);
      }
    } catch {
      return new Error(bodyText);
    }

    return new Error(bodyText);
  }

  return new Error(`API: ${response.status}`);
}

export async function loadPoints(): Promise<Point[]> {
  const response = await fetch(`${API_BASE_URL}/api/viz-data`, {
    cache: "no-store",
  });
  if (!response.ok) throw new Error(`API: ${response.status}`);

  const table = tableFromIPC(await response.arrayBuffer());
  const x = table.getChild("x");
  const y = table.getChild("y");
  const z = table.getChild("z");
  const cluster = table.getChild("cluster");
  const atlasId = table.getChild("atlas_id");
  const tileIndex = table.getChild("tile_index");

  if (!x || !y || !z || !cluster || !atlasId || !tileIndex) {
    throw new Error("Brakuje kolumn w danych API");
  }

  return Array.from({ length: table.numRows }, (_, i) => ({
    x: Number(x.get(i)),
    y: Number(y.get(i)),
    z: Number(z.get(i)),
    cluster: Number(cluster.get(i)),
    atlas_id: Number(atlasId.get(i)),
    tile_index: Number(tileIndex.get(i)),
  }));
}

export async function loadClusters(): Promise<ClusterInfo[]> {
  const response = await fetch(`${API_BASE_URL}/api/clusters`);
  if (!response.ok) throw await getApiError(response);
  return response.json();
}

export async function loadMeta(): Promise<DatasetMeta> {
  const response = await fetch(`${API_BASE_URL}/api/meta`);
  if (!response.ok) throw await getApiError(response);
  return response.json();
}

export async function loadSample(idx: number): Promise<SampleDetail> {
  const response = await fetch(`${API_BASE_URL}/api/samples/${idx}`);
  if (!response.ok) throw new Error(`API: ${response.status}`);
  return response.json();
}

export async function uploadSample(
  file: File,
  caption: string,
  category: string,
): Promise<UserSample> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("caption", caption);
  formData.append("category", category);

  const response = await fetch(`${API_BASE_URL}/api/infer`, {
    method: "POST",
    body: formData,
  });
  if (!response.ok) throw await getApiError(response);
  return response.json();
}

export async function loadUserSamples(): Promise<UserSample[]> {
  const response = await fetch(`${API_BASE_URL}/api/user-samples`);
  if (!response.ok) throw await getApiError(response);
  return response.json();
}