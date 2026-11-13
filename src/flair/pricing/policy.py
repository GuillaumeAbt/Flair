"""Thresholds and names shared by scoring and the price check."""

DEAL_MIN = 1.0  # cheaper than 90% of comparable jackets
RECHECK_MIN = 0.5  # search by model only above this score: the population it is meant for
SHORTLIST = 50  # per pass
WATCH_H = (6, 24, 48)  # collector revisits of the candidates: sold, and how fast
GONE = ("sold", "reserved", "gone")  # no longer buyable
