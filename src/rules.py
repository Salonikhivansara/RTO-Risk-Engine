
def recommend_action(rto_risk, payment_method="COD"):
    """
    Recommend an action based on RTO risk and payment method.
    """

    risk = float(rto_risk)
    payment = str(payment_method).strip().upper()

    if not 0 <= risk <= 1:
        raise ValueError("RTO risk must be between 0 and 1.")

    # Prepaid orders cannot be blocked from COD.
    if payment != "COD":
        if risk >= 0.60:
            return "WHATSAPP_CONFIRM"
        return "SHIP"

    # COD order actions.
    if risk >= 0.60:
        return "BLOCK_COD"
    elif risk >= 0.40:
        return "PUSH_PREPAID"
    elif risk >= 0.22:
        return "WHATSAPP_CONFIRM"
    else:
        return "SHIP"
