"""
City name -> main station codes, for cities a plain name search gets wrong.

The 2017 timetable only has station names, cut to 12 characters, so searching
them by text fails for a city when:
- its stations do not carry its name (Secunderabad and Kacheguda serve
  Hyderabad; Hazrat Nizamuddin and Anand Vihar serve Delhi);
- the timetable uses an older name (Bangalore, Allahabad, Mysore), or people
  still type one (Bombay, Madras);
- unrelated stations contain it ("goa" is in Goalpara, "patna" in
  Visakhapatna).

Codes are listed most important first: a train that stops at several stations
of a city is shown at the earliest one in the list.

Codes are the ones used in the 2017 data (for example BCT, not today's MMCT).
Every other query falls back to the name search in railway_repository.
"""

_CITIES: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("mumbai", "bombay"), ("CSMT", "BCT", "LTT", "BDTS", "DR", "DDR")),
    (("delhi",), ("NDLS", "DLI", "NZM", "ANVT", "DEE", "DEC", "DSA", "DSJ")),
    (("hyderabad",), ("HYB", "SC", "KCG")),
    (("chennai", "madras"), ("MAS", "MS")),
    (("bangalore", "bengaluru"), ("SBC", "YPR", "BNC", "KJM")),
    (("kolkata", "calcutta"), ("HWH", "SDAH", "KOAA", "SHM")),
    (("goa",), ("MAO", "KRMI", "THVM", "VSG")),
    (("patna",), ("PNBE", "RJPB", "DNR", "PPTA", "PNC")),
    (("varanasi", "banaras", "benares"), ("BSB", "MUV", "BCY")),
    (("agra",), ("AGC", "AF")),
    (("kochi", "cochin", "ernakulam"), ("ERS", "ERN")),
    (("trivandrum", "thiruvananthapuram"), ("TVC", "KCVL")),
    (("mangalore", "mangaluru"), ("MAJN", "MAQ")),
    (("mysore", "mysuru"), ("MYS",)),
    (("allahabad", "prayagraj"), ("ALD",)),
    (("visakhapatnam", "vizag"), ("VSKP",)),
    (("vadodara", "baroda"), ("BRC",)),
    (("kozhikode", "calicut"), ("CLT",)),
    (("surat",), ("ST",)),
]

CITY_STATIONS: dict[str, tuple[str, ...]] = {
    name: codes for names, codes in _CITIES for name in names
}


def stations_for_city(query: str) -> tuple[str, ...]:
    """Main station codes for a known city name, or () if it is not listed."""
    return CITY_STATIONS.get(" ".join(query.lower().split()), ())
