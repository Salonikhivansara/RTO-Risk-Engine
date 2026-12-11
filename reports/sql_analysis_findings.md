\# SQL Analysis Findings

\## RTO Risk Engine



All findings below are based on the refreshed synthetic dataset

of 300,000 orders.



\### 1. Overall Business Performance

\- Total Orders: 300,000

\- Total RTO Orders: 82,036

\- Overall RTO Rate: 27.35%



\### 2. Payment Method Analysis

\- COD Orders: 195,521

\- COD RTO Rate: 33.91%

\- Prepaid Orders: 104,479

\- Prepaid RTO Rate: 15.05%



COD orders have a substantially higher RTO rate

than prepaid orders.



\### 3. Product Category Analysis

\- Fashion: 28.24%

\- Footwear: 27.56%

\- Accessories: 27.17%

\- Home: 27.14%

\- Electronics: 27.13%

\- Beauty: 26.82%



Fashion has the highest category RTO rate.



\### 4. Courier Partner Analysis

\- Ecom Express: 28.04%

\- India Post: 27.96%

\- Xpressbees: 27.68%

\- Shadowfax: 27.67%

\- DTDC: 27.67%

\- Delhivery: 27.04%

\- Ekart: 26.70%

\- BlueDart: 26.01%



Ecom Express has the highest observed courier RTO rate,

while BlueDart has the lowest.



\### 5. Pincode Analysis

\- Highest RTO: 721002 — 30.20%

\- Lowest RTO: 110002 — 25.90%



Pincode-level RTO rates vary across locations.



\### 6. Customer Type Analysis

\- New Customers: 49,874 orders, 36.18% RTO

\- Repeat Customers: 250,126 orders, 25.58% RTO



New customers have a higher observed RTO rate.



\### 7. Address Quality Analysis

\- Score 1: 36.53%

\- Score 2: 36.79%

\- Score 3: 36.57%

\- Score 4: 23.29%

\- Score 5: 23.43%

\- Score 6: 23.31%

\- Score 7: 23.02%

\- Score 8: 23.40%

\- Score 9: 23.54%

\- Score 10: 23.57%



Orders with lower address quality scores have

higher observed RTO rates.



\### 8. Business Recommendations

1\. Introduce additional confirmation for high-risk COD orders.

2\. Encourage prepaid payments where appropriate.

3\. Monitor new customer orders more closely.

4\. Improve address validation.

5\. Monitor courier and pincode performance.



\### 9. Important Note

This project uses a synthetic dataset.

The findings demonstrate analytical methods and

should not be interpreted as verified real-world

business performance or causal relationships
