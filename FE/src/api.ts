import { tableFromIPC } from "apache-arrow";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

export type Point = {
  x: number;
  y: number;
  z: number;
  cluster: number;
  atlas_id: number;
  tile_index: number;
};

export type SampleDetail = {
  idx: number;
  image_url: string;
  category: string;
  caption: string;
};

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

export async function loadSample(idx: number): Promise<SampleDetail> {
  const response = await fetch(`${API_BASE_URL}/api/samples/${idx}`);
  if (!response.ok) throw new Error(`API: ${response.status}`);
  return response.json();
}