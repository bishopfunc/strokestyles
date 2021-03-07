import numpy as np
from numpy.linalg import norm
from scipy.special import i0
from numpy import cos, cosh

def radians( x ):
    return np.pi/180*x
#endf

I0 = lambda x: i0(x)

def ernst_association( p1, v1, p2, v2, r0,
    sigma_a = .27,  # tolerance to co-circularity; chosen to be optimal from doi:10.1371/journal.pcbi.1002520.g006
    sigma_b = .47,  # curvature; chosen to be optimal from doi:10.1371/journal.pcbi.1002520.g007 assuming a typo in reporting .57
                     flip_first = False,
                     flip_second = False,
                     use_exp_dist=True
    ):
    ''' Association field as described in 
        Ernst et al. (2012) Optimality of Human Contour Integration
        Implementation adapted from https://github.com/qbilius/autoart/blob/master/megztinis/megztinis.py
        with a fix to simplification math
        '''
    if flip_first:
        v1 = -v1
    if flip_second:
        v2 = -v2

    theta_1 = np.arctan2(v1[1], v1[0])
    theta_2 = np.arctan2(v2[1], v2[0])

    beta = theta_2 - theta_1 #interior_angle(v1, v2)
    d = p2-p1
    x, y = d
    theta_1 = np.arctan2(v1[1], v1[0])
    r = norm(p1 - p2)

    alpha = np.arctan2(y,x)-theta_1 # angle of a line connecting the two centers (minus ei orientation)

    if use_exp_dist:
        Ad = np.exp(-r/(r0*2)) # But an exponential decay with distance should be more perceptually accurate.
    else:
        Ad = np.exp(-(r**2)/(2*r0**2)) # A Gaussina makes it easier to tune the results

    # TODO Need to investigate further, see Wagemans on proximity

    # There is a typo in the paper and code for the simplification (the 4 in the second term)
    #At = np.cosh( np.cos(beta/2-alpha)/(sigma_a**2) + 4*np.cos(beta/2)/(sigma_b**2) )
    # At /= (4 * np.pi**2 * i0(1./sigma_a**2) * i0(1./sigma_b**2))

    At  = cosh(1.0*cos(beta/2)/sigma_b**2 + 1.0*cos(alpha - beta/2)/sigma_a**2) #/(np.pi**2*i0(1.0/sigma_a**2)*i0(1.0/sigma_b**2))
    At /= (4 * np.pi**2 * I0(1./sigma_a**2) * I0(1./sigma_b**2))

    At /= 0.602 # <- for the paramters given

    # Non simplified von-mises formulation
    # At = 0.5 * (geom.von_mises(beta/2, 1./sigma_a**2, alpha)*geom.von_mises(beta/2, 1./sigma_b**2, 0.) +
    #             geom.von_mises(beta/2, 1./sigma_a**2, alpha + np.pi)*geom.von_mises(beta/2, 1./sigma_b**2, np.pi))

    A = Ad*At

    if np.isnan(A):
        A = 0
    return A

## utils
def mod_2pi(th):
    u = th / (2 * np.pi)
    return 2 * np.pi * (u - np.floor(u + 0.5))
#endf
     
def rbf(x, sigma):
    return np.exp(-x**2 / (2*sigma**2))
#endf

def acute(theta):    
    theta = abs(mod_2pi(theta))
    if theta > np.pi/2:
        theta = np.pi - theta
    return theta
#endf

def angle_between(a, b):
    return np.arctan2( a[0]*b[1] - a[1]*b[0], a[0]*b[0] + a[1]*b[1] )

def interior_angle(a, b):    
    th = np.arccos(np.clip(np.dot(a,b) / np.sqrt(np.dot(a, a) * np.dot(b, b)), -1, 1))
    if th > np.pi / 2:
        th = np.pi - th
    return th
#endf

def cocircularity(p1, v1, p2, v2, sigma_d, sigma_psi=radians(25), angle_limit=50, get_psi=False, flip_second=False, stats={}):
    ''' Association field model from
        Yen, S. C., & Finkel, L. H. 1998. /Extraction of perceptually salient contours by striate cortical networks/
        Returns cocircularity between hermite pair p1,v1 and p2, v2
        sigma_d and sigma_psi define the spread of the field over distance and angles respectively'''
    d = p2 - p1

    if flip_second:
        v2 = -v2

    w = rbf(np.sqrt(d[0]**2 + d[1]**2), sigma_d) 
    
    theta = np.arctan2(v1[1], v1[0])
    psi = np.arctan2(v2[1], v2[0])
    phi = 2. * np.arctan2(d[1], d[0]) - theta
    
    # Seems to be necessary. 
    stats['ang'] = interior_angle(v1, v2)
    if interior_angle(v1, v2) > radians(angle_limit): #np.pi/4:
        if get_psi:
            return phi, 0.
        else:
            return 0.
    
    alpha = acute(psi - phi)
    w *= rbf(alpha, sigma_psi)

    # My take on the angle constraints from paper appendix (need to consider only acute angle which is not described in the paper)
    if acute(np.arctan(d[1]/d[0]) - theta) > radians(angle_limit): #np.pi/4:
        if get_psi:
            return phi, 0.
        else:
            return 0.
    if acute(np.arctan(-d[1]/-d[0]) - psi) > radians(angle_limit): #np.pi/4:
        if get_psi:
            return phi, 0.
        else:
            return 0.
        
    if get_psi:
        return phi, w
    return w
#endf
