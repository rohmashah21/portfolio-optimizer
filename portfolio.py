import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Choose Assets
# -----------------------------
assets = ['AAPL', 'MSFT', 'TLT', 'VNQ']  
# Stocks, Bonds ETF, REIT ETF

# -----------------------------
# Step 2: Get Data
# -----------------------------
data = yf.download(assets, start="2023-01-01")['Close']

returns = data.pct_change().dropna()

# -----------------------------
# Step 3: Mean & Covariance
# -----------------------------
mean_returns = returns.mean()
cov_matrix = returns.cov()

# -----------------------------
# Step 4: Simulation
# -----------------------------
num_portfolios = 30

results = []

for i in range(num_portfolios):
    weights = np.random.random(len(assets))
    weights = weights / np.sum(weights)

    portfolio_return = np.sum(weights * mean_returns) * 252
    portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)

    sharpe = portfolio_return / portfolio_vol

    results.append([portfolio_return, portfolio_vol, sharpe, weights])

# Convert to DataFrame
df = pd.DataFrame(results, columns=['Return', 'Volatility', 'Sharpe', 'Weights'])

# -----------------------------
# Step 5: Best Portfolio
# -----------------------------
best = df.loc[df['Sharpe'].idxmax()]

print("BEST PORTFOLIO")
print("Return:", best['Return'])
print("Risk:", best['Volatility'])
print("Weights:", best['Weights'])

# -----------------------------
# Step 6: Plot Efficient Frontier
# -----------------------------
plt.scatter(df['Volatility'], df['Return'], c=df['Sharpe'])
plt.xlabel("Risk")
plt.ylabel("Return")
plt.title("Efficient Frontier")
plt.show()