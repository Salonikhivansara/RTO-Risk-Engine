
-- RTO RISK ENGINE: SQL FEATURE ANALYSIS

-- 1. Overall order summary
SELECT
    COUNT(*) AS total_orders,
    SUM(is_rto) AS total_rto_orders,
    ROUND(AVG(is_rto) * 100, 2) AS rto_percentage
FROM orders;


-- 2. RTO rate by payment method
SELECT
    payment_method,
    COUNT(*) AS total_orders,
    SUM(is_rto) AS rto_orders,
    ROUND(AVG(is_rto) * 100, 2) AS rto_percentage
FROM orders
GROUP BY payment_method
ORDER BY rto_percentage DESC;


-- 3. RTO rate by product category
SELECT
    product_category,
    COUNT(*) AS total_orders,
    SUM(is_rto) AS rto_orders,
    ROUND(AVG(is_rto) * 100, 2) AS rto_percentage
FROM orders
GROUP BY product_category
ORDER BY rto_percentage DESC;


-- 4. Courier partner comparison
SELECT
    courier_partner,
    COUNT(*) AS total_orders,
    SUM(is_rto) AS rto_orders,
    ROUND(AVG(is_rto) * 100, 2) AS rto_percentage
FROM orders
GROUP BY courier_partner
ORDER BY rto_percentage ASC;


-- 5. Pincode-level RTO analysis
SELECT
    pincode,
    COUNT(*) AS total_orders,
    SUM(is_rto) AS rto_orders,
    ROUND(AVG(is_rto) * 100, 2) AS rto_percentage
FROM orders
GROUP BY pincode
HAVING COUNT(*) >= 10
ORDER BY rto_percentage DESC;


-- 6. Customer order history analysis
SELECT
    CASE
        WHEN customer_past_orders = 0 THEN 'New Customer'
        ELSE 'Repeat Customer'
    END AS customer_type,
    COUNT(*) AS total_orders,
    ROUND(AVG(is_rto) * 100, 2) AS rto_percentage
FROM orders
GROUP BY customer_type;


-- 7. Address quality analysis
SELECT
    address_quality_score,
    COUNT(*) AS total_orders,
    ROUND(AVG(is_rto) * 100, 2) AS rto_percentage
FROM orders
GROUP BY address_quality_score
ORDER BY address_quality_score;
