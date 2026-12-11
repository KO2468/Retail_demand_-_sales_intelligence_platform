-- Project : Store Sales (DEPI)
-- Stage   : 2 - SQL Database
-- Author  : Belal Mostafa Atta
-- ------------------------------------------------------------
-- Step 2: load the cleaned CSV files into the tables
USE StoreSales;
GO
declare @folder nvarchar(300) = N'C:\StoreSales\cleaned\';
declare @sql nvarchar(MAX);
-- 1) direct loads
set @sql = N'BULK insert stores FROM ''' + @folder + N'stores.csv'' WITH (FORMAT=''CSV'', FIRSTROW=2, FIELDTERMINATOR='','', TABLOCK);';
exec (@sql);
set @sql = N'BULK insert oil FROM ''' + @folder + N'oil.csv'' WITH (FORMAT=''CSV'', FIRSTROW=2, FIELDTERMINATOR='','', TABLOCK);';
exec (@sql);
set @sql = N'BULK insert transactions FROM ''' + @folder + N'transactions.csv'' WITH (FORMAT=''CSV'', FIRSTROW=2, FIELDTERMINATOR='','', TABLOCK);';
exec (@sql);
-- 2) staging loads
set @sql = N'BULK insert stg_holidays FROM ''' + @folder + N'holidays_events.csv'' WITH (FORMAT=''CSV'', FIRSTROW=2, FIELDTERMINATOR='','', CODEPAGE=''65001'', TABLOCK);';
exec (@sql);
set @sql = N'BULK insert stg_train FROM ''' + @folder + N'train.csv'' WITH (FORMAT=''CSV'', FIRSTROW=2, FIELDTERMINATOR='','', TABLOCK);';
exec (@sql);
set @sql = N'BULK insert stg_test FROM ''' + @folder + N'test.csv'' WITH (FORMAT=''CSV'', FIRSTROW=2, FIELDTERMINATOR='','', TABLOCK);';
EXEC (@sql);
GO
-- 3) fill the final tables from staging
insert into families (family)
select distinct family from stg_train order by family;
insert into holidays_events ([date], [type], locale, locale_name, [description], transferred)
select [date], [type], locale, locale_name, [description],
       case when lower(ltrim(rtrim(transferred))) = 'true' then 1 else 0 end
from stg_holidays;
insert into sales (id, [date], store_nbr, family_id, sales, onpromotion)
select t.id, t.[date], t.store_nbr, f.family_id, t.sales, t.onpromotion
from stg_train t join families f on f.family = t.family;
insert into test (id, [date], store_nbr, family_id, onpromotion)
select t.id, t.[date], t.store_nbr, f.family_id, t.onpromotion
from stg_test t join families f on f.family = t.family;
go
declare @folder2 nvarchar(300) = N'C:\StoreSales\cleaned\';
declare @sql2 nvarchar(MAX) = N'BULK insert sample_submission FROM ''' + @folder2 + N'sample_submission.csv'' WITH (FORMAT=''CSV'', FIRSTROW=2, FIELDTERMINATOR='','', TABLOCK);';
EXEC (@sql2);
GO
-- 4) indexes (created after loading, which is faster)
create unique index idx_sales_key   on sales (date, store_nbr, family_id);
create index idx_sales_store        on sales (store_nbr);
create index idx_sales_family       on sales (family_id);
create index idx_holidays_date      on holidays_events (date);
create index idx_transactions_store on transactions (store_nbr);
create index idx_test_key           on test (date, store_nbr, family_id);
go
-- 5) drop staging tables
drop table stg_train;
drop table stg_test;
drop table stg_holidays;
go
-- 6) check: row counts (expected: 54, 33, 1218, 350, 83488, 3000888, 28512, 28512)
select 'stores' as tbl, count(*) as rows_count from stores
union all select 'families', count(*) from families
union all select 'oil', count(*) from oil
union all select 'holidays_events', count(*) from holidays_events
union all select 'transactions', count(*) from transactions
union all select 'sales', count(*) from sales
union all select 'test', count(*) from test
union all select 'sample_submission', count(*) from sample_submission;
go
