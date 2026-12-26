# stock_rules.py
# All the stock maths from the project proposal, in four small functions.


def expected_remaining(opening, refill, sold, damaged, returns):
    # Proposal formula: how many items SHOULD be on the shelf at day end
    return opening + refill - sold - damaged + returns


def compare_counts(expected, actual, tolerance=1):
    # Negative difference = items are missing, positive = extra items
    difference = actual - expected
    if difference < -tolerance:
        return "Unexplained shortage"
    if difference > tolerance:
        return "Extra stock"
    return "Matched"


def stock_status(actual, low_threshold):
    # Red = sold out, orange = low stock, green = healthy
    if actual <= 0:
        return "Sold out"
    if actual <= low_threshold:
        return "Low stock"
    return "Healthy"


def refill_needed(target, actual):
    # max(0, ...) stops the answer from going negative on a full shelf
    return max(0, target - actual)
