def recommend_action(rto_risk):

    if rto_risk >= 0.60:
        return "BLOCK_COD"

    elif rto_risk >= 0.40:
        return "PUSH_PREPAID"

    elif rto_risk >= 0.25:
        return "WHATSAPP_CONFIRM"

    else:
        return "SHIP"


# Test business rules
if __name__ == "__main__":

    test_risks = [0.75, 0.50, 0.30, 0.15]

    print("RTO BUSINESS RULES TEST")
    print("-----------------------")

    for risk in test_risks:
        action = recommend_action(risk)

        print(
            f"RTO Risk: {risk * 100:.0f}%"
            f" | Action: {action}"
        )