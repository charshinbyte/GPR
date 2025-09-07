import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

csv = pd.read_csv('US Coffee C Futures Historical Data (3).csv')
df = pd.DataFrame(csv)
df = df[::-1]


COFFEE_Y = np.array(df['Price'])
COFFEE_X = np.arange(len(COFFEE_Y))
COFFEE_HIGH = np.array(df['High'])
COFFEE_LOW = np.array(df['Low'])