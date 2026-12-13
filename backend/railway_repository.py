import re
import threading
from functools import lru_cache
from typing import Any

try:
    from backend.city_stations import stations_for_city
    from backend.time_utils import calculate_route_duration
    from backend.train_db import DB_FILE, connect, ensure_database
except ModuleNotFoundError:
    # Allow running backend scripts directly from the backend directory.
    from city_stations import stations_for_city
    from time_utils import calculate_route_duration
    from train_db import DB_FILE, connect, ensure_database


MIN_NAME_QUERY_LENGTH = 3

# The dataset cuts station names to this many characters.
TRUNCATED_NAME_LENGTH = 12

# Column names returned for route stops (kept identical to the original CSV
# headers so the /trains/{number} API response is unchanged).
_ROUTE_COLUMNS = """
    train_no AS "Train No",
    train_name AS "Train Name",
    seq AS "SEQ",
    station_code AS "Station Code",
    station_name AS "Station Name",
    arrival_time AS "Arrival time",
    departure_time AS "Departure Time",
    distance AS "Distance",
    source_station AS "Source Station",
    source_station_name AS "Source Station Name",
    destination_station AS "Destination Station",
    destination_station_name AS "Destination Station Name"
"""


class RailwayRepository:
    """Read-only access to the timetable stored in SQLite."""

    def __init__(self, db_path=DB_FILE):
        self._db_path = db_path
        self._local = threading.local()
        self._ready = False
        self._ready_lock = threading.Lock()
        self._route_cache = lru_cache(maxsize=256)(self._load_route)

    # -- connection -----------------------------------------------------------

    def _conn(self):
        if not self._ready:
            with self._ready_lock:
                if not self._ready:
                    ensure_database(self._db_path)
                    self._ready = True

        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = connect(self._db_path)
            self._local.connection = connection
        return connection

    # -- routes ---------------------------------------------------------------

    def _load_route(self, train_number: str) -> tuple[dict, ...]:
        rows = self._conn().execute(
            f"SELECT {_ROUTE_COLUMNS} FROM stops WHERE train_no = ? ORDER BY seq",
            (train_number,),
        ).fetchall()
        return tuple(dict(row) for row in rows)

    def find_train_route(
        self,
        train_number: str,
    ) -> list[dict[str, Any]]:

        route = self._route_cache(str(train_number).strip())
        return [dict(stop) for stop in route]

    # -- stations -------------------------------------------------------------

    def find_stations(
        self,
        query: str,
    ) -> list[dict[str, Any]]:

        query = query.strip().lower()

        if not query:
            return []

        city_codes = stations_for_city(query)
        if city_codes:
            return self._stations_by_code(city_codes)

        rows = self._conn().execute(
            """
            SELECT station_code, station_name, name_lower,
                   lower(station_code) = :q AS is_code
            FROM stations
            WHERE lower(station_code) = :q
               OR instr(name_lower, :q) > 0
               OR (length(name_lower) = :cut AND instr(:q, name_lower) = 1)
            ORDER BY first_row
            """,
            {"q": query, "cut": TRUNCATED_NAME_LENGTH},
        ).fetchall()

        # The best kind of match wins, so "MAS" is only Chennai Central and
        # "agra cantt" is not diluted by partial matches: an exact code, then
        # the query as whole words of a name, then a name the dataset cut
        # short ("chennai central" -> "CHENNAI CENT"), then any substring.
        by_code = [row for row in rows if row["is_code"]]

        # Very short queries ("a", "ne") only ever match station codes; as
        # name text they would match thousands of stations.
        if by_code or len(query) < MIN_NAME_QUERY_LENGTH:
            return _as_stations(by_code)

        whole_word = re.compile(rf"(?<!\w){re.escape(query)}(?!\w)")
        whole = [row for row in rows if whole_word.search(row["name_lower"] or "")]
        if whole:
            return _as_stations(whole)

        truncated = [row for row in rows if query.startswith(row["name_lower"] or "\0")]
        return _as_stations(truncated or rows)

    def _stations_by_code(self, codes: tuple[str, ...]) -> list[dict[str, Any]]:
        """One entry per code, in the given order (a code can have several spellings)."""

        rows = self._conn().execute(
            f"""
            SELECT station_code, station_name FROM stations
            WHERE station_code IN ({",".join("?" * len(codes))})
            ORDER BY first_row
            """,
            codes,
        ).fetchall()
        by_code: dict[str, Any] = {}
        for row in rows:
            by_code.setdefault(row["station_code"], row)
        return _as_stations([by_code[code] for code in codes if code in by_code])

    # -- search ---------------------------------------------------------------

    def search_trains(
        self,
        origin: str | list[str],
        destination: str | list[str],
    ) -> list[dict[str, Any]]:
        """
        Find direct trains from any of the origin station codes to any of
        the destination station codes. Each train appears at most once.

        Codes are given most important first. A train serving several of
        them is shown at the most important one it stops at, so a Mumbai
        train is listed from CSMT at 14:00, not from Dadar at 14:15.
        """

        origin_codes = _normalize_codes(origin)
        destination_codes = _normalize_codes(destination)

        if not origin_codes or not destination_codes:
            return []

        rows = self._conn().execute(
            f"""
            SELECT
                o.train_no, o.train_name,
                o.seq AS origin_seq, o.station_code AS origin_code,
                o.station_name AS origin_name, o.departure_time,
                o.distance AS origin_distance,
                d.seq AS dest_seq, d.station_code AS dest_code,
                d.station_name AS dest_name, d.arrival_time,
                d.distance AS dest_distance
            FROM stops o
            JOIN stops d ON d.train_no = o.train_no
            WHERE o.station_code IN ({",".join("?" * len(origin_codes))})
              AND d.station_code IN ({",".join("?" * len(destination_codes))})
              AND o.seq < d.seq
              AND o.station_code != d.station_code
            """,
            (*origin_codes, *destination_codes),
        ).fetchall()

        best_by_train: dict[str, dict[str, Any]] = {}
        best_keys: dict[str, tuple[int, float]] = {}

        for row in rows:
            train_number = row["train_no"]
            route = self._route_cache(train_number)

            origin_index = _position(route, row["origin_seq"])
            destination_index = _position(route, row["dest_seq"])
            if origin_index is None or destination_index is None:
                continue

            candidate = {
                "train_number": train_number,
                "train_name": row["train_name"],
                "origin_code": row["origin_code"],
                "origin_name": row["origin_name"],
                "destination_code": row["dest_code"],
                "destination_name": row["dest_name"],
                "departure_time": row["departure_time"],
                "arrival_time": row["arrival_time"],
                "duration_minutes": calculate_route_duration(
                    route=route,
                    origin_index=origin_index,
                    destination_index=destination_index,
                ),
                "distance_km": _safe_distance(row["origin_distance"], row["dest_distance"]),
                "source": "static_schedule_2017",
            }

            # Duration only decides between equally important station pairs.
            key = (
                origin_codes.index(row["origin_code"])
                + destination_codes.index(row["dest_code"]),
                _duration_key(candidate),
            )
            if train_number not in best_keys or key < best_keys[train_number]:
                best_keys[train_number] = key
                best_by_train[train_number] = candidate

        return list(best_by_train.values())


def _as_stations(rows) -> list[dict[str, Any]]:
    return [
        {"Station Code": row["station_code"], "Station Name": row["station_name"]}
        for row in rows
    ]


def _position(route: tuple[dict, ...], seq: int) -> int | None:
    for index, stop in enumerate(route):
        if stop["SEQ"] == seq:
            return index
    return None


def _normalize_codes(codes: str | list[str]) -> list[str]:
    if isinstance(codes, str):
        codes = [codes]
    return [c.strip().upper() for c in codes if c and c.strip()]


def _safe_distance(start, end) -> float | None:
    if start is None or end is None:
        return None
    return round(float(end) - float(start), 2)


def _duration_key(train: dict[str, Any]) -> float:
    duration = train.get("duration_minutes")
    return float("inf") if duration is None else duration
