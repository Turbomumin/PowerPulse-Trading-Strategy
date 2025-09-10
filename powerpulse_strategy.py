import pandas as pd
import numpy as np
import yfinance as yf

class ElectricityDataFetcher:
    def __init__(self, file_path: str):
        """
        Initialize fetcher with a CSV containing 'Demand_MW' values and no weekends.
        """
        self.file_path = 'C:/Users/jakob/Downloads/Electricity_Demand_Data.csv'
        self.demand_data = self._load_data()

    def _load_data(self):
        """
        Load and clean demand data, assigning business-day dates from 2015-01-01.
        """
        try:
            df = pd.read_csv(self.file_path, header=None, names=['Demand_MW'])  # read as 1-column with name
            df['Demand_MW'] = pd.to_numeric(df['Demand_MW'], errors='coerce')  # force float
            df = df.dropna()

            # Generate matching business-day date range
            dates = pd.date_range(start='2015-01-01', periods=len(df), freq='B')
            df['Date'] = dates
            return df[['Date', 'Demand_MW']]
        except Exception as e:
            print(f"Error loading electricity data: {e}")
            return pd.DataFrame(columns=['Date', 'Demand_MW'])


    def generate_electricity_data(self, start_date='2015-01-01', end_date='2020-10-01'):
        """
        Return filtered demand data for a given date range.
        """
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        return self.demand_data[(self.demand_data['Date'] >= start) & (self.demand_data['Date'] <= end)].reset_index(drop=True)

    def calculate_signals(self, electricity_data, window=30, threshold=2.0):
        """
        Calculate trading signals based on electricity demand Z-score.
        """
        data = electricity_data.copy()
        data['Rolling_Mean'] = data['Demand_MW'].rolling(window=window).mean()
        data['Rolling_Std'] = data['Demand_MW'].rolling(window=window).std()
        data['Z_Score'] = (data['Demand_MW'] - data['Rolling_Mean']) / data['Rolling_Std']

        conditions = [
            data['Z_Score'] > threshold,
            data['Z_Score'] < -threshold,
            (data['Z_Score'] >= -threshold) & (data['Z_Score'] <= threshold)
        ]
        data['Signal'] = np.select(conditions, ['GROWTH', 'DEFENSIVE', 'NEUTRAL'], default='NEUTRAL')
        return data

    def get_etf_data(self, start_date='2015-01-01', end_date='2020-10-01', etf_mapping=None):
        """
        Download ETF price data from Yahoo Finance.
        """
        tickers = list(etf_mapping.keys())
        try:
            data = yf.download(tickers, start=start_date, end=end_date, progress=False)
            prices = data['Adj Close'] if 'Adj Close' in data.columns else data['Close']
            return prices.reset_index()
        except:
            print("ETF data download failed.")
            return pd.DataFrame()

import matplotlib.pyplot as plt

class PowerPulseStrategy:
    def __init__(self, file_path, initial_capital=100000, window=30, threshold=2.0):
        self.file_path = file_path
        self.initial_capital = initial_capital
        self.window = window
        self.threshold = threshold

        self.etf_mapping = {
            'EXH9.DE': 'Utilities',
            'EXH1.DE': 'Energy',
            'EXV6.DE': 'Healthcare',
            'EXH5.DE': 'Consumer Staples',
            'EXSA.DE': 'S&P 500'
        }

        self.allocation_rules = {
            'GROWTH': {'EXH9.DE': 0.5, 'EXH1.DE': 0.5},
            'DEFENSIVE': {'EXV6.DE': 0.5, 'EXH5.DE': 0.5},
            'NEUTRAL': {'EXSA.DE': 1.0}
        }

        self.fetcher = ElectricityDataFetcher(file_path)

    def backtest_strategy(self, signal_data, price_data):
        signal_data['Date'] = pd.to_datetime(signal_data['Date'])
        price_data['Date'] = pd.to_datetime(price_data['Date'])

        # Merge demand signals with ETF price data
        merged = pd.merge(signal_data[['Date', 'Signal', 'Z_Score']], price_data, on='Date', how='inner')

        portfolio_value = [self.initial_capital]
        current_holdings = {}
        positions = []
        trades = []
        current_signal = 'NEUTRAL'
        in_drawdown = False
        peak_value = self.initial_capital

        for i, row in merged.iterrows():
            date = row['Date']
            signal = row['Signal']

            # === Portfolio Value ===
            current_value = sum(shares * row[ticker] for ticker, shares in current_holdings.items()) if current_holdings else portfolio_value[-1]
            peak_value = max(peak_value, current_value)
            drawdown = (current_value - peak_value) / peak_value

            # === Drawdown Control ===
            if drawdown < -0.30:
                in_drawdown = True
                signal = 'CASH'
            elif in_drawdown and drawdown >= 0:
                in_drawdown = False
                signal = row['Signal']  # resume real signal

            # === Volatility Filter ===
            if 'EXSA.DE' in row:
                if i >= 20:
                    recent_prices = merged['EXSA.DE'].iloc[i-19:i+1]
                    vol = recent_prices.pct_change().std() * np.sqrt(252) * 100
                    if vol > 30:
                        signal = 'DEFENSIVE'

            # === Rebalancing ===
            if signal != current_signal or i == 0:
                allocation = self.allocation_rules.get(signal, {})
                new_holdings = {
                    ticker: (current_value * weight) / row[ticker]
                    for ticker, weight in allocation.items()
                } if allocation else {}

                trades.append({
                    'Date': date,
                    'Signal': signal,
                    'Portfolio_Value': current_value,
                    'Holdings': new_holdings
                })

                current_holdings = new_holdings
                current_signal = signal

            portfolio_value.append(current_value)

            positions.append({
                'Date': date,
                'Signal': signal,
                'Portfolio_Value': current_value,
                'Drawdown': drawdown
            })

        return pd.DataFrame(positions), pd.DataFrame(trades), merged


    def analyze_performance(self, results_df, merged_data):
        results_df['Strategy_Returns'] = results_df['Portfolio_Value'].pct_change()

        spy_start = merged_data['EXSA.DE'].iloc[0]
        spy_end = merged_data['EXSA.DE'].iloc[-1]
        spy_return = (spy_end / spy_start - 1) * 100

        strat_start = results_df['Portfolio_Value'].iloc[0]
        strat_end = results_df['Portfolio_Value'].iloc[-1]
        strat_return = (strat_end / strat_start - 1) * 100

        strat_vol = results_df['Strategy_Returns'].std() * np.sqrt(252) * 100
        spy_vol = merged_data['EXSA.DE'].pct_change().std() * np.sqrt(252) * 100

        max_drawdown = ((results_df['Portfolio_Value'] / results_df['Portfolio_Value'].cummax()) - 1).min() * 100

        sharpe_strat = (strat_return - 2.0) / strat_vol if strat_vol else 0
        sharpe_spy = (spy_return - 2.0) / spy_vol if spy_vol else 0

        return {
            'PowerPulse Strategy': {
                'Total Return (%)': strat_return,
                'Annualized Volatility (%)': strat_vol,
                'Sharpe Ratio': sharpe_strat,
                'Maximum Drawdown (%)': max_drawdown
            },
            'SPY Benchmark': {
                'Total Return (%)': spy_return,
                'Annualized Volatility (%)': spy_vol,
                'Sharpe Ratio': sharpe_spy,
                'Maximum Drawdown (%)': ((merged_data['EXSA.DE'] / merged_data['EXSA.DE'].cummax()) - 1).min() * 100
            }
        }

    def create_visuals(self, signal_data, results_df, merged_data):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

        # Plot 1: Demand and Signals
        ax1.plot(signal_data['Date'], signal_data['Demand_MW'], label='Demand (MW)', alpha=0.6)
        ax1.axhline(y=signal_data['Demand_MW'].mean(), linestyle='--', color='gray', label='Mean')

        ax1.scatter(signal_data[signal_data['Signal'] == 'GROWTH']['Date'],
                    signal_data[signal_data['Signal'] == 'GROWTH']['Demand_MW'],
                    color='green', label='Growth Signal', s=20)

        ax1.scatter(signal_data[signal_data['Signal'] == 'DEFENSIVE']['Date'],
                    signal_data[signal_data['Signal'] == 'DEFENSIVE']['Demand_MW'],
                    color='red', label='Defensive Signal', s=20)

        ax1.set_title("Electricity Demand with Signals")
        ax1.legend()
        ax1.grid(True)

        # Plot 2: Portfolio vs SPY
        strategy_norm = results_df['Portfolio_Value'] / results_df['Portfolio_Value'].iloc[0] * 100
        spy_norm = merged_data['EXSA.DE'] / merged_data['EXSA.DE'].iloc[0] * 100

        ax2.plot(results_df['Date'], strategy_norm, label='PowerPulse Strategy')
        ax2.plot(merged_data['Date'], spy_norm, label='SPY Benchmark', linestyle='--')
        ax2.set_title("Strategy vs SPY (Normalized)")
        ax2.set_ylabel("Normalized Return")
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.show()

    def run_complete_analysis(self):
        print("Running PowerPulse Strategy...")

        demand_data = self.fetcher.generate_electricity_data()
        if demand_data.empty:
            raise ValueError("Electricity demand data is empty. Check the CSV file.")

        signal_data = self.fetcher.calculate_signals(demand_data, self.window, self.threshold)

        print("Loading ETF data...")
        price_data = self.fetcher.get_etf_data(
            start_date=demand_data['Date'].min().strftime('%Y-%m-%d'),
            end_date=demand_data['Date'].max().strftime('%Y-%m-%d'),
            etf_mapping=self.etf_mapping
        )
        if price_data.empty:
            raise ValueError("ETF price data download failed.")

        results_df, trades_df, merged_data = self.backtest_strategy(signal_data, price_data)

        metrics = self.analyze_performance(results_df, merged_data)

        print("\nPerformance Summary:")
        print(pd.DataFrame(metrics).T.round(2))

        self.create_visuals(signal_data, results_df, merged_data)

        return {
            'signal_data': signal_data,
            'results': results_df,
            'trades': trades_df,
            'performance': metrics
        }


if __name__ == "__main__":
    file_path = "daily_demand_no_weekends (1).csv"  # adjust if renamed
    strategy = PowerPulseStrategy(
        file_path=file_path,
        initial_capital=100000,
        window=30,
        threshold=2.0
    )

    results = strategy.run_complete_analysis()
