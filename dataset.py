import numpy as np
import pandas as pd

pl = np.round(np.random.uniform(1.0,7.0,50),1)
pw = np.round(np.random.uniform(0.1,3.0,50),1)

l = (pl>4.5)&(pw>1.5)
l = l.astype(int)

df = pd.DataFrame({
    "pl":pl,
    "pw":pw,
    "l":l
})

df.to_csv("test1.csv",index=False)

print(df)