
def recommend_action(rto_risk, payment_method="COD"):
    """
    Recommend a business action based on predicted RTO risk.

    Model classification threshold: 0.21
    Business action thresholds:
        Below 0.22: SHIP
        0.22 to below 0.40: WHATSAPP_CONFIRM
        0.40 to below 0.60: PUSH_PREPAID
        0.60 and above: BLOCK_COD for COD orders

    Prepaid orders are never assigned COD-specific actions.
    """

    risk = float(rto_risk)
    payment = str(payment_method).strip().upper()

    if not 0 <= risk <= 1:
        raise ValueError(
            "RTO risk must be between 0 and 1."
        )

    if payment not in ("COD", "PREPAID"):
        raise ValueError(
            "Payment method must be COD or Prepaid."
        )

    if payment == "PREPAID":
        if risk >= 0.60:
            return "WHATSAPP_CONFIRM"

        return "SHIP"

    if risk >= 0.60:
        return "BLOCK_COD"

    elif risk >= 0.40:
        return "PUSH_PREPAID"

    elif risk >= 0.22:
        return "WHATSAPP_CONFIRM"

    return "SHIP"
