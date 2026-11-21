import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

RAW_DIR = Path("data/raw")
FRED_URL = "https://api.stlouisfed.org/fred"
API_KEY = os.getenv("FRED_API")
WORLD_CATEGORY_ID = 32459
US_NATIONAL_TAGS = "usa;nation"
CATALOG_FIELDS = (
    "title",
    "observation_start",
    "observation_end",
    "frequency_short",
    "last_updated",
    "popularity",
)


def _catalog_path():
    return RAW_DIR / "fred_catalog" / "catalog.json"


def _save_json(path, data, overwrite=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary_path = Path(output.name)
        try:
            json.dump(data, output, ensure_ascii=False)
            output.write("\n")
            output.close()
            if overwrite:
                temporary_path.replace(path)
            else:
                path.hardlink_to(temporary_path)
        finally:
            temporary_path.unlink(missing_ok=True)


class macroLoader:
    def __init__(self, api_key=None):
        self.api_key = API_KEY if api_key is None else api_key

    def _request(self, session, endpoint, **params):
        if(not self.api_key):
            raise ValueError("Set FRED_API or pass api_key to macroLoader().")

        # Pace requests below FRED's 120-per-minute limit.
        sleep(max(0, getattr(self, "_next_request", 0) - monotonic()))
        self._next_request = monotonic() + 0.55
        try:
            with session.get(f"{FRED_URL}/{endpoint}",
                             params={**params, "api_key": self.api_key, "file_type": "json"},
                             timeout=30) as response:
                 response.raise_for_status()
                 return response.json()
        except requests.HTTPError as error:
            # Requests includes the full URL (and API key) in its exceptions.
            raise RuntimeError(
                f"FRED {endpoint} failed with HTTP {error.response.status_code}."
            ) from None
        except requests.RequestException as error:
            raise RuntimeError(f"FRED {endpoint} failed ({type(error).__name__}).") from None

    @staticmethod
    def _session():
        session = requests.Session()
        retry = Retry(total=4,
                      backoff_factor=1,
                      status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods={"GET"},
                      raise_on_status=False)
        session.mount("https://", HTTPAdapter(max_retries=retry))
        return session

    def _series(self, session, endpoint, **params):
        yield from self._pages(
            session, endpoint, "seriess", limit=1000, order_by="series_id", **params
        )

    def _pages(self, session, endpoint, result_key, **params):
        offset = 0
        while(True):
            page = self._request(session, endpoint, offset=offset, **params)
            batch = page[result_key]
            count = page["count"]
            if(not batch and offset < count):
                if not batch:
                    print(f"Warning: FRED returned an empty page at offset {offset}/{count}")
                    break
            yield from batch
            offset += len(batch)
            if(offset >= count):
                return

    def fetch_series(self, series_id, overwrite=False):
        """Return raw FRED observation records, using the saved JSON unless refreshed."""
        if not isinstance(series_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", series_id):
            raise ValueError("Enter a valid FRED series ID.")

        path = RAW_DIR / "fred_series" / f"{series_id}.json"
        if not overwrite:
            try:
                with path.open(encoding="utf-8") as saved_series:
                    return json.load(saved_series)
            except FileNotFoundError:
                pass

        with self._session() as session:
            observations = list(self._pages(
                session, "series/observations", "observations",
                series_id=series_id, limit=100000, sort_order="asc",
            ))

        try:
            _save_json(path, observations, overwrite=overwrite)
        except FileExistsError:
            if overwrite:
                raise
            # Another fetch published the cache while this request was in flight.
            with path.open(encoding="utf-8") as saved_series:
                return json.load(saved_series)
        return observations

    def searchFRED(self, tags):
        """Return the series metadata matching all the given FRED tags."""
        tag_names = tags if isinstance(tags, str) else ";".join(tags)
        with self._session() as session:
            return pd.DataFrame(self._series(session, "tags/series", tag_names=tag_names))

    def fetch_catalog(self, overwrite=False):
        """Load the saved catalog if present, or fetch fresh metadata from FRED."""
        if not overwrite:
            try:
                with _catalog_path().open(encoding="utf-8") as saved_catalog:
                    return json.load(saved_catalog)
            except FileNotFoundError:
                pass

        with self._session() as session:
            world = self._series(session, "category/series", category_id=WORLD_CATEGORY_ID)
            us = self._series(session, "tags/series", tag_names=US_NATIONAL_TAGS)
            groups = [
                (WORLD_CATEGORY_ID, "World", world),
                (None, "United States", us),
            ]
            children = [
                {
                    "id": category_id,
                    "name": name,
                    "series": {
                        record["id"]: {field: record.get(field) for field in CATALOG_FIELDS}
                        for record in records
                    },
                    "children": [],
                }
                for category_id, name, records in groups
            ]
        return {
            "id": 0,
            "name": "FRED",
            "series": {},
            "children": children,
        }

    def save_catalog(self, catalog=None):
        """Save a catalog and return its JSON path. Raise if the path already exists."""
        path = _catalog_path()
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"FRED catalog already exists at {path}")

        if(catalog is None):
            catalog = self.fetch_catalog()

        _save_json(path, catalog)
        return path
