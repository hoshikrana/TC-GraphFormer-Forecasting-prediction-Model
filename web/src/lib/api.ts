import { CatalogData, StormDetail, ForecastRecord, ResearchMetricsData } from "./types";

const BASE_URL = "/data/v1";

export async function fetchCatalog(): Promise<CatalogData> {
  const res = await fetch(`${BASE_URL}/catalog.json`);
  if (!res.ok) {
    throw new Error(`Failed to load catalog: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchStorm(stormId: string): Promise<StormDetail> {
  const res = await fetch(`${BASE_URL}/storms/${stormId}.json`);
  if (!res.ok) {
    throw new Error(`Failed to load storm ${stormId}: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchForecast(stormId: string, sampleId: string): Promise<ForecastRecord> {
  const res = await fetch(`${BASE_URL}/forecasts/${stormId}/${sampleId}.json`);
  if (!res.ok) {
    throw new Error(`Failed to load forecast ${sampleId}: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchResearchMetrics(): Promise<ResearchMetricsData> {
  const res = await fetch(`${BASE_URL}/research_metrics.json`);
  if (!res.ok) {
    throw new Error(`Failed to load research metrics: ${res.statusText}`);
  }
  return res.json();
}

