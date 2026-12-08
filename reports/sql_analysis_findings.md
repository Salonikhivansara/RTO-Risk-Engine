
# SQL Analysis Findings
## RTO Risk Engine

### 1. Overall Business Performance
- Total Orders: 300,000
- Total RTO Orders: 94,641
- Delivered Orders: 205,359
- Overall RTO Rate: 31.55%

### 2. Payment Method Analysis
- COD Orders: 195,179
- COD RTO Rate: 40.06%
- Prepaid Orders: 104,821
- Prepaid RTO Rate: 15.69%

**Finding:** COD orders have a significantly higher RTO rate than prepaid orders.

### 3. Customer Analysis
- New Customer RTO Rate: 45.77%
- Repeat Customer RTO Rate: 30.53%

**Finding:** New customers show a higher RTO rate.

### 4. Address Quality Analysis
- Address scores 1–3: Approximately 45% RTO
- Address scores 4–10: Approximately 25–26% RTO

**Finding:** Poor address quality is associated with higher RTO.

### 5. Product Category Analysis
- Footwear: 31.72%
- Beauty: 31.56%
- Electronics: 31.55%
- Home: 31.48%
- Fashion: 31.43%

**Finding:** RTO rates are similar across product categories.

### 6. Courier Partner Analysis
- Delhivery: 31.48%
- BlueDart: 31.50%
- Xpressbees: 31.55%
- Ecom Express: 31.66%

**Finding:** Courier differences are small in this synthetic dataset.

### 7. Pincode Analysis
- Highest observed RTO rate: 700001 (32.25%)
- Lowest observed RTO rate: 700002 (31.19%)

**Finding:** Pincode-level analysis helps identify geographic patterns.

### Business Recommendations
1. Encourage high-risk COD customers to use prepaid payment.
2. Confirm risky orders through WhatsApp before shipping.
3. Improve address verification.
4. Monitor new customers more carefully.
5. Track courier and pincode performance.

### Dataset Note
This project uses 300,000 synthetically generated orders.
The findings are illustrative and do not represent actual company performance.
