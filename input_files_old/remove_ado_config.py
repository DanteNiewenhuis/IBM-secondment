# %%

import os
import shutil

# %%

if "ado" in os.listdir("/home/dniewenhuis/.config"):
    print("Removing ADO folder")
    
    shutil.rmtree("/home/dniewenhuis/.config/ado")

else: 
    print("No ADO folder to remove")

# %%
