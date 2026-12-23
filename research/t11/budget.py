"""Original stack150 budget, shared by research and paper allocation."""
import math
def allocate(core,s1,s2,phase_multiplier=1.):
 values=[float(x) for x in (core,s1,s2,phase_multiplier)]
 if any(not math.isfinite(x) or x<0 for x in values):raise ValueError('invalid enhanced weight')
 c=min(1.,values[0]);a=min(1.5,values[1]*values[3]);b=min(1.,max(0.,2.-a),values[2])
 return {'Core':c,'S1':a,'S2':b}
