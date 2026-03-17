import logging
import os
import random
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional

import holidays
import numpy as np
import pandas as pd


logger = logging.getLogger(__name__) 


class RealisticSalesDataGenerator:
    """Create more realistic retail sales data with business patterns, multiple files, and partitioned outputs"""

    def __init__(self, start_date: str = "2022-01-01", end_date: str = "2023-12-31"):
        self.start_date = pd.to_datetime(start_date)  
        self.end_date = pd.to_datetime(end_date)  
        self.us_holidays = holidays.US()  # load US holiday calender so data can react to holiday dates

        # store setup/configswhere each store gets its own location, size, and normal traffic baseline
        self.stores = {
            'store_001': {'location': 'New York', 'size': 'large', 'base_traffic': 1000},
            'store_002': {'location': 'Los Angeles', 'size': 'large', 'base_traffic': 950},
            'store_003': {'location': 'Chicago', 'size': 'medium', 'base_traffic': 700},
            'store_004': {'location': 'Houston', 'size': 'medium', 'base_traffic': 650},
            'store_005': {'location': 'Phoenix', 'size': 'small', 'base_traffic': 400},
            'store_006': {'location': 'Philadelphia', 'size': 'medium', 'base_traffic': 600},
            'store_007': {'location': 'San Antonio', 'size': 'small', 'base_traffic': 350},
            'store_008': {'location': 'San Diego', 'size': 'medium', 'base_traffic': 550},
            'store_009': {'location': 'Dallas', 'size': 'large', 'base_traffic': 850},
            'store_010': {'location': 'Miami', 'size': 'medium', 'base_traffic': 600}
        }

        # products grouped by category, each one has price, margin, and a kind of seasonal behavior
        self.product_categories = {
            'Electronics': {
                'ELEC_001': {'name': 'Smartphone', 'price': 699, 'margin': 0.15, 'seasonality': 'holiday'},
                'ELEC_002': {'name': 'Laptop', 'price': 999, 'margin': 0.12, 'seasonality': 'back_to_school'},
                'ELEC_003': {'name': 'Headphones', 'price': 199, 'margin': 0.25, 'seasonality': 'holiday'},
                'ELEC_004': {'name': 'Tablet', 'price': 499, 'margin': 0.18, 'seasonality': 'holiday'},
                'ELEC_005': {'name': 'Smart Watch', 'price': 299, 'margin': 0.20, 'seasonality': 'fitness'}
            },
            'Clothing': {
                'CLTH_001': {'name': 'T-Shirt', 'price': 29, 'margin': 0.50, 'seasonality': 'summer'},
                'CLTH_002': {'name': 'Jeans', 'price': 79, 'margin': 0.45, 'seasonality': 'all_year'},
                'CLTH_003': {'name': 'Jacket', 'price': 149, 'margin': 0.40, 'seasonality': 'winter'},
                'CLTH_004': {'name': 'Dress', 'price': 89, 'margin': 0.48, 'seasonality': 'summer'},
                'CLTH_005': {'name': 'Shoes', 'price': 119, 'margin': 0.42, 'seasonality': 'all_year'}
            },
            'Home': {
                'HOME_001': {'name': 'Coffee Maker', 'price': 79, 'margin': 0.30, 'seasonality': 'holiday'},
                'HOME_002': {'name': 'Blender', 'price': 49, 'margin': 0.35, 'seasonality': 'summer'},
                'HOME_003': {'name': 'Vacuum Cleaner', 'price': 199, 'margin': 0.28, 'seasonality': 'spring'},
                'HOME_004': {'name': 'Air Purifier', 'price': 149, 'margin': 0.32, 'seasonality': 'all_year'},
                'HOME_005': {'name': 'Toaster', 'price': 39, 'margin': 0.40, 'seasonality': 'holiday'}
            },
            'Sports': {
                'SPRT_001': {'name': 'Yoga Mat', 'price': 29, 'margin': 0.55, 'seasonality': 'fitness'},
                'SPRT_002': {'name': 'Dumbbells', 'price': 49, 'margin': 0.45, 'seasonality': 'fitness'},
                'SPRT_003': {'name': 'Running Shoes', 'price': 129, 'margin': 0.38, 'seasonality': 'spring'},
                'SPRT_004': {'name': 'Bicycle', 'price': 399, 'margin': 0.25, 'seasonality': 'summer'},
                'SPRT_005': {'name': 'Tennis Racket', 'price': 89, 'margin': 0.35, 'seasonality': 'summer'}
            }
        }

        # flatten nested category structure into one product lookup dict, easier later in loops
        self.all_products = {}
        for category, products in self.product_categories.items():
            for product_id, product_info in products.items():
                self.all_products[product_id] = {**product_info, 'category': category}  # copy product fields and attach category name too

    def get_seasonality_factor(self, date: pd.Timestamp, seasonality_type: str) -> float:
        """Return a demand multiplier based on date and seasonality type"""
        day_of_year = date.dayofyear  #  for smooth seasonal wave calculations

        if seasonality_type == 'holiday':
            # demand is stronger during Nov-Dec and around major holidays
            if date.month in [11, 12]:
                return 1.5 + 0.3 * np.sin(2 * np.pi * (day_of_year - 300) / 60)  # holiday-ish peak curve
            elif date in self.us_holidays:
                return 1.3  # one-day holiday boost
            else:
                return 1.0  # normal days

        elif seasonality_type == 'summer':
            # peak-ish during summer months, smoother than a hard cutoff
            return 1.0 + 0.4 * np.sin(2 * np.pi * (day_of_year - 80) / 365)

        elif seasonality_type == 'winter':
            # winter products like jackets can peak around Dec-Feb
            return 1.0 + 0.3 * np.sin(2 * np.pi * (day_of_year + 90) / 365)

        elif seasonality_type == 'back_to_school':
            # late summer bump for things like laptops, maybe school-related items
            if date.month in [8, 9]:
                return 1.4
            else:
                return 0.9  # slightly below normal outside that period

        elif seasonality_type == 'fitness':
            # New Year spike + another mild bump before summer
            if date.month == 1:
                return 1.5
            elif date.month in [5, 6]:
                return 1.3
            else:
                return 1.0

        elif seasonality_type == 'spring':
            # spring demand curve for products that sell better in that season
            return 1.0 + 0.3 * np.sin(2 * np.pi * (day_of_year - 20) / 365)

        else:  # all_year or anything else not treated specially
            return 1.0

    def get_day_of_week_factor(self, date: pd.Timestamp) -> float:
        """Return multiplier based on weekday/weekend traffic pattern"""
        dow = date.dayofweek  # Monday=0, Sunday=6
        dow_factors = [0.9, 0.85, 0.85, 0.9, 1.1, 1.3, 1.2]  # weekends busier, early weekdays a bit slower
        return dow_factors[dow]

    def generate_promotions(self) -> pd.DataFrame:
        """Build a promotion calendar with major events + random flash sales"""
        promotions = []  # collect promo rows here first, convert to DataFrame at the end

        # each tuple = (event name, month, day, duration in days, discount)
        major_events = [
            ('Black Friday', 11, 4, 5, 0.25),  
            ('Cyber Monday', 11, 4, 2, 0.20),
            ('Christmas Sale', 12, 15, 10, 0.15),
            ('New Year Sale', 1, 1, 7, 0.20),
            ('Presidents Day', 2, 15, 3, 0.15),
            ('Memorial Day', 5, 25, 3, 0.15),
            ('July 4th Sale', 7, 1, 5, 0.15),
            ('Labor Day', 9, 1, 3, 0.15),
            ('Back to School', 8, 1, 14, 0.10),
        ]

        current_date = self.start_date
        while current_date <= self.end_date:
            year = current_date.year  # generate each year's promo events separately

            for event_name, month, day, duration, discount in major_events:
                if event_name == 'Black Friday':
                    # Black Friday moves each year, so calculate 4th Thursday then add one day
                    november = pd.Timestamp(year, 11, 1)
                    thursdays = pd.date_range(november, november + timedelta(days=30), freq='W-THU')
                    event_date = thursdays[3] + timedelta(days=1)
                else:
                    try:
                        event_date = pd.Timestamp(year, month, day)  # fixed-date event
                    except:
                        continue  # if some weird date issue happens, skip it and keep going

                if self.start_date <= event_date <= self.end_date:
                    for d in range(duration):
                        promo_date = event_date + timedelta(days=d)  # spread promo across multi-day window
                        if promo_date <= self.end_date:
                            promo_products = random.sample(
                                list(self.all_products.keys()),
                                k=random.randint(5, 15)
                            )  # only some products go on promo, not every single one
                            for product_id in promo_products:
                                promotions.append({
                                    'date': promo_date,
                                    'product_id': product_id,
                                    'promotion_type': event_name,
                                    'discount_percent': discount
                                })

            current_date = current_date + pd.DateOffset(years=1)  # jump to next year for the next pass

        # random flash sales on about 5% of days, makes dataset feel less too-perfect/predictable
        n_flash_sales = int((self.end_date - self.start_date).days * 0.05)
        flash_dates = pd.date_range(self.start_date, self.end_date, periods=n_flash_sales)

        for date in flash_dates:
            promo_products = random.sample(list(self.all_products.keys()), k=random.randint(3, 8))
            for product_id in promo_products:
                promotions.append({
                    'date': date,
                    'product_id': product_id,
                    'promotion_type': 'Flash Sale',
                    'discount_percent': random.uniform(0.1, 0.3)  # variable discount instead of fixed
                })

        return pd.DataFrame(promotions)  # final promo calendar table

    def generate_store_events(self) -> pd.DataFrame:
        """Create store-level disruptions like closures or renovations"""
        events = []

        for store_id, store_info in self.stores.items():
            # closures are like weather issue, technical outage, etc, complete drop in activity
            n_closures = random.randint(2, 5)
            closure_dates = pd.date_range(self.start_date, self.end_date, periods=n_closures)

            for date in closure_dates:
                events.append({
                    'store_id': store_id,
                    'date': date,
                    'event_type': 'closure',
                    'impact': -1.0  # -100% means effectively shut
                })

            # some stores have a renovation period with partial business impact
            if random.random() < 0.3:  # about 30% chance a store gets one
                renovation_start = self.start_date + timedelta(days=random.randint(100, 600))
                renovation_duration = random.randint(7, 21)

                for d in range(renovation_duration):
                    reno_date = renovation_start + timedelta(days=d)
                    if reno_date <= self.end_date:
                        events.append({
                            'store_id': store_id,
                            'date': reno_date,
                            'event_type': 'renovation',
                            'impact': -0.3  # roughly 30% business reduction
                        })

        return pd.DataFrame(events)

    def generate_sales_data(self, output_dir: str = "/tmp/sales_data") -> Dict[str, List[str]]:
        """Generate sales-related datasets and save them as partitioned parquet files"""
        os.makedirs(output_dir, exist_ok=True)  # create root output dir if missing, dont fail if already there

        # make supplementary tables first because they influence daily sales behavior
        promotions_df = self.generate_promotions()
        store_events_df = self.generate_store_events()

        # keep track of all files written; downstream tasks can use this dictionary directly
        file_paths = {
            'sales': [],
            'inventory': [],
            'customer_traffic': [],
            'promotions': [],
            'store_events': []
        }

        # save promotions table once
        promotions_path = os.path.join(output_dir, "promotions/promotions.parquet")
        os.makedirs(os.path.dirname(promotions_path), exist_ok=True)
        promotions_df.to_parquet(promotions_path, index=False)
        file_paths['promotions'].append(promotions_path)

        # save store-events table once
        events_path = os.path.join(output_dir, "store_events/events.parquet")
        os.makedirs(os.path.dirname(events_path), exist_ok=True)
        store_events_df.to_parquet(events_path, index=False)
        file_paths['store_events'].append(events_path)

        # now simulate day by day across the full time range
        current_date = self.start_date

        while current_date <= self.end_date:
            date_str = current_date.strftime('%Y-%m-%d')  # useful in filenames and logging
            logger.info(f"Generating data for {date_str}")

            # these lists hold one day's worth of data before saving to parquet
            daily_sales_data = []
            daily_traffic_data = []
            daily_inventory_data = []

            # simulate each store for this date
            for store_id, store_info in self.stores.items():
                base_traffic = store_info['base_traffic']  # each store starts with its own baseline

                # traffic gets adjusted by weekday and holiday effects
                dow_factor = self.get_day_of_week_factor(current_date)
                is_holiday = current_date in self.us_holidays
                holiday_factor = 1.3 if is_holiday else 1.0

                # weather is random, but clipped so it doesnt become too extreme
                weather_factor = np.random.normal(1.0, 0.1)
                weather_factor = max(0.5, min(1.2, weather_factor))

                # store events like closure or renovation can cut traffic
                store_event_impact = 1.0
                if not store_events_df.empty:
                    event = store_events_df[
                        (store_events_df['store_id'] == store_id) &
                        (store_events_df['date'] == current_date)
                    ]
                    if not event.empty:
                        store_event_impact = 1.0 + event.iloc[0]['impact']  # closure => 0.0, renovation => 0.7

                # this is the store-day foot traffic estimate after all factors
                store_traffic = int(
                    base_traffic * dow_factor * holiday_factor *
                    weather_factor * store_event_impact *
                    np.random.normal(1.0, 0.05)  # small extra noise so days arent too identical
                )

                daily_traffic_data.append({
                    'date': current_date,
                    'store_id': store_id,
                    'customer_traffic': store_traffic,
                    'weather_impact': weather_factor,
                    'is_holiday': is_holiday
                })

                # now estimate sales for each product in this store on this day
                for product_id, product_info in self.all_products.items():
                    seasonality_factor = self.get_seasonality_factor(
                        current_date, product_info['seasonality']
                    )  # product-specific seasonal demand signal

                    promotion_factor = 1.0
                    discount_percent = 0.0
                    if not promotions_df.empty:
                        promo = promotions_df[
                            (promotions_df['date'] == current_date) &
                            (promotions_df['product_id'] == product_id)
                        ]
                        if not promo.empty:
                            discount_percent = promo.iloc[0]['discount_percent']
                            promotion_factor = 1.0 + (discount_percent * 3)  # promo boosts demand in a simple/intuitive way

                    # large stores can sell more;expensive items usually sell fewer units
                    size_factor = {'large': 1.0, 'medium': 0.7, 'small': 0.5}[store_info['size']]
                    price_factor = 1.0 / (1.0 + product_info['price'] / 100)

                    base_quantity = store_traffic * 0.001 * size_factor * price_factor  # rough demand base before promo/seasonal shifts

                    quantity = int(
                        base_quantity * seasonality_factor * promotion_factor *
                        np.random.normal(1.0, 0.2)  # product-level randomness
                    )
                    quantity = max(0, quantity)  # prevent negative quantities

                    actual_price = product_info['price'] * (1 - discount_percent)  # selling price after discount
                    revenue = quantity * actual_price
                    cost = quantity * product_info['price'] * (1 - product_info['margin'])  # estimate cost from margin

                    if quantity > 0:
                        daily_sales_data.append({
                            'date': current_date,
                            'store_id': store_id,
                            'product_id': product_id,
                            'category': product_info['category'],
                            'quantity_sold': quantity,
                            'unit_price': product_info['price'],
                            'discount_percent': discount_percent,
                            'revenue': revenue,
                            'cost': cost,
                            'profit': revenue - cost
                        })  # only save row if something actually sold, keeps output cleaner

                    # simple inventory snapshot; could be made smarter later, but enough for synthetic use
                    inventory_level = random.randint(50, 200)
                    reorder_point = random.randint(20, 50)

                    daily_inventory_data.append({
                        'date': current_date,
                        'store_id': store_id,
                        'product_id': product_id,
                        'inventory_level': inventory_level,
                        'reorder_point': reorder_point,
                        'days_of_supply': inventory_level / max(1, quantity)  # avoid divide-by-zero if no sales
                    })

            # save one sales file per day in a date-partitioned folder structure
            if daily_sales_data:
                sales_df = pd.DataFrame(daily_sales_data)
                sales_path = os.path.join(
                    output_dir,
                    f"sales/year={current_date.year}/month={current_date.month:02d}/day={current_date.day:02d}/"
                    f"sales_{date_str}.parquet"
                )
                os.makedirs(os.path.dirname(sales_path), exist_ok=True)
                sales_df.to_parquet(sales_path, index=False)
                file_paths['sales'].append(sales_path)

            # save one traffic file per day, also partitioned by date
            if daily_traffic_data:
                traffic_df = pd.DataFrame(daily_traffic_data)
                traffic_path = os.path.join(
                    output_dir,
                    f"customer_traffic/year={current_date.year}/month={current_date.month:02d}/day={current_date.day:02d}/"
                    f"traffic_{date_str}.parquet"
                )
                os.makedirs(os.path.dirname(traffic_path), exist_ok=True)
                traffic_df.to_parquet(traffic_path, index=False)
                file_paths['customer_traffic'].append(traffic_path)

            # inventory is saved weekly on Sundays, not every single day
            if daily_inventory_data and current_date.dayofweek == 6:
                inventory_df = pd.DataFrame(daily_inventory_data)
                inventory_path = os.path.join(
                    output_dir,
                    f"inventory/year={current_date.year}/week={current_date.isocalendar()[1]:02d}/"
                    f"inventory_{date_str}.parquet"
                )
                os.makedirs(os.path.dirname(inventory_path), exist_ok=True)
                inventory_df.to_parquet(inventory_path, index=False)
                file_paths['inventory'].append(inventory_path)

            current_date = current_date + timedelta(days=1)  # move sim forward by one day

        # make one small metadata summary so later tasks know what was generated
        metadata = {
            'generation_date': datetime.now().isoformat(),
            'start_date': self.start_date.isoformat(),
            'end_date': self.end_date.isoformat(),
            'n_stores': len(self.stores),
            'n_products': len(self.all_products),
            'file_counts': {k: len(v) for k, v in file_paths.items()},
            'total_files': sum(len(v) for v in file_paths.values())
        }

        metadata_df = pd.DataFrame([metadata])
        metadata_path = os.path.join(output_dir, "metadata/generation_metadata.parquet")
        os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
        metadata_df.to_parquet(metadata_path, index=False)  # save metadata as parquet too, consistent with rest of pipeline

        logger.info(f"Generated {metadata['total_files']} files")
        logger.info(f"Sales files: {len(file_paths['sales'])}")
        logger.info(f"Output directory: {output_dir}")

        return file_paths  # return all produced file paths so downstream tasks know exactly where to read from