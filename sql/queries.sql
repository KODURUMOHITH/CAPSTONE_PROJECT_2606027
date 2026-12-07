-- 1. Subscriber count by city
SELECT city, COUNT(*) AS subscribers FROM subscribers GROUP BY city ORDER BY subscribers DESC;

-- 2. Successful recharge amount by status
SELECT status, COUNT(*) AS rows, SUM(amount_inr) AS amount_inr FROM recharges GROUP BY status;

-- 3. Monthly successful recharge totals
SELECT substr(recharge_date,1,7) AS month, SUM(amount_inr) AS total_inr FROM recharges WHERE status='success' GROUP BY month ORDER BY month;

-- 4. Rank subscribers by successful recharge amount
WITH totals AS (SELECT subscriber_id, SUM(amount_inr) AS total FROM recharges WHERE status='success' GROUP BY subscriber_id) SELECT subscriber_id,total,RANK() OVER (ORDER BY total DESC) AS spend_rank FROM totals ORDER BY spend_rank LIMIT 20;
