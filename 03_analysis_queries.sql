-- project : store sales (depi)
-- stage   : 2 - sql database
-- author  : belal mostafa atta
-- ------------------------------------------------------------
-- step 3: analysis queries (t-sql), same questions as the eda notebook
use storesales;
go
-- 1. total sales per month
select left(convert(char(10), [date], 23), 7) as [month], round(sum(sales), 0) as total_sales
from sales
group by left(convert(char(10), [date], 23), 7)
order by [month];
-- 2. top 10 product families and their share of total sales
select top 10 f.family,
  round(sum(s.sales), 0) as total_sales,
  round(100.0 * sum(s.sales) / (select sum(sales) from sales), 1) as pct_of_total
from sales s
join families f on f.family_id = s.family_id
group by f.family
order by total_sales desc;
-- 3. average sales per store, by store type
select st.[type], count(distinct st.store_nbr) as stores,
 round(sum(s.sales) / count(distinct st.store_nbr), 0) as avg_sales_per_store
from sales s
join stores st on st.store_nbr = s.store_nbr
group by st.[type]
order by avg_sales_per_store desc;
-- 4. top 5 cities by share of sales
select top 5 st.city,
 round(100.0 * sum(s.sales) / (select sum(sales) from sales), 1) as pct_of_total
from sales s
join stores st on st.store_nbr = s.store_nbr
group by st.city
order by pct_of_total desc;
-- 5. average sales by day of week (1 = monday ... 7 = sunday)
select dow_num, day_name, round(avg(sales), 1) as avg_sales
from (select sales,
      ((datepart(weekday, [date]) + @@datefirst - 2) % 7) + 1 as dow_num,
      datename(weekday, [date]) as day_name
    from sales
) x
group by dow_num, day_name
order by dow_num;
-- 6. average sales by month (full years 2014-2016)
select month([date]) as [month], round(avg(sales), 1) as avg_sales
from sales
where year([date]) between 2014 and 2016
group by month([date])
order by [month];
-- 7a. share of rows on promotion, per year
select year([date]) as [year],
    round(100.0 * avg(case when onpromotion > 0 then 1.0 else 0 end), 1) as pct_rows_on_promo
from sales
group by year([date])
order by [year];
-- 7b. average sales with / without promotion
select on_promo, round(avg(sales), 1) as avg_sales
from (select sales, case when onpromotion > 0 then 1 else 0 end as on_promo from sales) x
group by on_promo;
-- 8. monthly sales vs average oil price
select left(convert(char(10), [date], 23), 7) as [month],
   round(sum(total_sales), 0) as sales,
   round(avg(oil_price), 2)   as avg_oil
from v_daily_sales
group by left(convert(char(10), [date], 23), 7)
order by [month];
-- 9. top 10 busiest store-days (transactions vs sales)
select top 10 t.[date], t.store_nbr, t.transactions, round(sum(s.sales), 0) as sales
from transactions t
join sales s on s.[date] = t.[date] and s.store_nbr = t.store_nbr
group by t.[date], t.store_nbr, t.transactions
order by t.transactions desc;
-- 10. dates missing from the data (e.g. dec 25)
declare @min_date date = (select min([date]) from sales);
declare @max_date date = (select max([date]) from sales);
with cal as (
    select @min_date as d
    union all
    select dateadd(day, 1, d) from cal where d < @max_date
)
select d as missing_date
from cal
where d not in (select distinct [date] from sales)
option (maxrecursion 0);
go
