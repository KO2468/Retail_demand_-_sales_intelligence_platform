-- project : store sales (depi)
-- stage   : 2 - sql database
-- author  : belal mostafa atta
-- ------------------------------------------------------------
-- store sales database (sql server / t-sql)
-- step 1: create the database, tables, and views
if db_id('storesales') is null create database storesales;
go
use storesales;
go
drop view if  exists v_sales;
drop view if  exists v_daily_sales;
drop table if exists sample_submission;
drop table if exists test;
drop table if exists sales;
drop table if exists transactions;
drop table if exists holidays_events;
drop table if exists oil;
drop table if exists families;
drop table if exists stores;
drop table if exists stg_train;
drop table if exists stg_test;
drop table if exists stg_holidays;
go
create table stores (
    store_nbr int          not null primary key,
    city      nvarchar(50) not null,
    state     nvarchar(50) not null,
    [type]    char(1)      not null,
    [cluster] int          not null
);
create table families (
    family_id int identity(1,1) primary key,
    family    varchar(50) not null unique
);
create table oil (
    [date]     date          not null primary key,
    dcoilwtico decimal(10,2) not null
);
create table holidays_events (
    holiday_id  int identity(1,1) primary key,
    [date]      date          not null,
    [type]      varchar(30)   not null,
    locale      varchar(30)   not null,
    locale_name nvarchar(60)  not null,
    [description] nvarchar(200) not null,
    transferred bit           not null
);
create table transactions (
    [date]       date not null,
    store_nbr    int  not null references stores(store_nbr),
    transactions int  not null,
    primary key ([date], store_nbr)
);
-- training data (train.csv)
create table sales (
    id          int not null primary key,
    [date]      date  not null,
    store_nbr   int   not null references stores(store_nbr),
    family_id   int   not null references families(family_id),
    sales       float not null,
    onpromotion int   not null
);
-- test data (test.csv)
create table test (
    id          int  not null primary key,
    [date]      date not null,
    store_nbr   int  not null references stores(store_nbr),
    family_id   int  not null references families(family_id),
    onpromotion int  not null
);
create table sample_submission (
    id    int   not null primary key references test(id),
    sales float not null
);
-- temporary staging tables (hold raw csv text before we link family_id)
create table stg_train (
    id int, [date] date, store_nbr int, family varchar(50), sales float, onpromotion int
);
create table stg_test (
    id int, [date] date, store_nbr int, family varchar(50), onpromotion int
);
create table stg_holidays (
    [date] date, [type] varchar(30), locale varchar(30), locale_name nvarchar(60),
    [description] nvarchar(200), transferred varchar(10)
);
go
create view v_sales as
select s.id, s.[date], s.store_nbr, st.city, st.state, st.[type] as store_type, st.[cluster],
       f.family, s.sales, s.onpromotion
from sales s
join stores   st on st.store_nbr = s.store_nbr
join families f  on f.family_id  = s.family_id;
go
create view v_daily_sales as
select s.[date],
       sum(s.sales)       as total_sales,
       sum(s.onpromotion) as items_on_promo,
       o.dcoilwtico       as oil_price
from sales s
left join oil o on o.[date] = s.[date]
group by s.[date], o.dcoilwtico;
go