import sys
R="/export/home/bgschwen/supernovae-thesis/.venv/mach-sweep-original"
sys.path[:0]=[R+"/astronomix-fd-riemann", R+"/fd_riemann_rerun_overlay"]
import jax; jax.config.update("jax_platforms","cpu")
import jax.numpy as jnp, numpy as np
from Praktikum_Datenzubereitung.physikalische_einheiten import PhysicalScaling
from Praktikum_Datenzubereitung.physikalische_cooling import build_schure2009_cie_cooling
from astronomix._modules._cooling._cooling import update_temperature_implicit, get_temperature_from_pressure
import astronomix
print("astronomix aus:", astronomix.__file__)
for n in (0.1, 10.0):
    sc=PhysicalScaling(box_size_pc=100.0, hydrogen_number_density_cm3=n, temperature_K=1e4, gamma=5/3,
                       mean_molecular_weight=0.61, mass_per_hydrogen_nucleus=1.4)
    cfg,par=build_schure2009_cie_cooling(sc, 1e4, "implicit")
    rho=jnp.array([1.0]); 
    for P_over_rho in (2.17, 3.4):
        T0=get_temperature_from_pressure(rho, rho*P_over_rho, par.hydrogen_mass_fraction, par.metal_mass_fraction)
        row=[]
        for dt in (3.4e-5, 1e-4, 5e-4, 2.6e-3):
            T1=update_temperature_implicit(rho,T0,dt,par.hydrogen_mass_fraction,par.metal_mass_fraction,5/3,cfg.cooling_curve_config,par.cooling_curve_params)
            rev=jnp.where(T1>par.floor_temperature,T1,T0)
            row.append(f"dt={dt:.1e}: implizit {float(T1[0]/T0[0]):.3f} -> nach Revert {float(rev[0]/T0[0]):.3f}")
        print(f"n={n:5g} P/rho={P_over_rho}: T0/Floor={float(T0[0]/par.floor_temperature):.2f} | "+" | ".join(row))
