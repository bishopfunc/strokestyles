# One-vs-one junction classification procedure
#
import numpy as np
import pdb
brk = pdb.set_trace

def prior(jun, priors):
    priors = {
        'null': priors[0],
        'blunt': priors[1],
        'Y': priors[2],
        'elbow': priors[3],
        'T': priors[4]
    }
    kind = jun['kind']
    if kind in priors:
        return priors[kind]
    return 1.

def concavity(jun):
    CT, CY = jun['CT'], jun['CY']
    if jun['kind'] == 'T':
        return CT #CT/(CT + CY)
    return CY #CY/(CT + CY)


def to_proba(pi, pj):
    # return np.exp(pi) / (np.exp(pi) + np.exp(pj))
    if pi > 0.:
        return pi / (pi + pj)
    return 0.

def morpho_classify(J, i, j, priors):
    cover_i, cover_j = J[i]['cover'], J[j]['cover']
    shape_i, shape_j = J[i]['shape'], J[j]['shape']
    pi = cover_i * shape_i * prior(J[i], priors)
    pj = cover_j * shape_j * prior(J[j], priors)
    return to_proba(pi, pj), to_proba(pj, pi)
    return (to_proba(cover_i, cover_j) *
            to_proba(shape_i, shape_j) *
            prior(J[i], priors),
            to_proba(cover_j, cover_i) *
            to_proba(shape_j, shape_i) *
            prior(J[j], priors))

    if pi > pj:
        return i, to_proba(pi, pj)
    else:
        return j, to_proba(pj, pi)

def topo_classify(J, i, j, priors):
    cover_i, cover_j = J[i]['cover'], J[j]['cover']
    shape_i, shape_j = J[i]['shape'], J[j]['shape']
    trans_i, trans_j = concavity(J[i]), concavity(J[j])
    alpha_i, alpha_j = J[i]['alpha'], J[j]['alpha']
    pi = trans_i * alpha_i * cover_i * shape_i * prior(J[i], priors)
    pj = trans_j * alpha_j * cover_j * shape_j * prior(J[j], priors)
    return to_proba(pi, pj), to_proba(pj, pi)
    return (to_proba(cover_i, cover_j) *
            to_proba(shape_i, shape_j) *
            to_proba(trans_i, trans_j) *
            to_proba(alpha_i, alpha_j) *
            prior(J[i], priors),
            to_proba(cover_j, cover_i) *
            to_proba(shape_j, shape_i) *
            to_proba(trans_j, trans_i) *
            to_proba(alpha_j, alpha_i) *
            prior(J[j], priors))

    if pi > pj:
        return i, to_proba(pi, pj)
    else:
        return j, to_proba(pj, pi)

def T_classify(J, i, j, priors):
    cover_i, cover_j = J[i]['cover'], J[j]['cover']
    shape_i, shape_j = J[i]['shape'], J[j]['shape']
    trans_i, trans_j = concavity(J[i]), concavity(J[j])
    alpha_i, alpha_j = J[i]['alpha'], J[j]['alpha']
    r_i, r_j = J[i]['radius'], J[j]['radius']
    gt_i, gt_j = J[i]['split_gc'], J[j]['split_gc']

    pi = trans_i * alpha_i * cover_i * shape_i * r_i * gt_i * prior(J[i], priors)
    pj = trans_j * alpha_j * cover_j * shape_j * r_j * gt_j * prior(J[j], priors)
    return to_proba(pi, pj), to_proba(pj, pi)
    return (to_proba(cover_i, cover_j) *
            to_proba(shape_i, shape_j) *
            to_proba(trans_i, trans_j) *
            to_proba(alpha_i, alpha_j) *
            to_proba(gt_i, gt_j) *
            prior(J[i], priors),
            to_proba(cover_j, cover_i) *
            to_proba(shape_j, shape_i) *
            to_proba(trans_j, trans_i) *
            to_proba(alpha_j, alpha_i) *
            to_proba(gt_j, jt_i) *
            prior(J[j], priors))

    if pi > pj:
        return i, to_proba(pi, pj)
    else:
        return j, to_proba(pj, pi)

def is_topological(J):
    return J['kind'] not in ['null', 'blunt']


def classify(J, i, j, priors):
    pi = prior(J[i], priors)
    pj = prior(J[j], priors)

    # Always valid terms
    pi *= J[i]['cover']
    pj *= J[j]['cover']
    # if is_topological(J[i]) and is_topological(J[j]):
    pi *= J[i]['shape']
    pj *= J[j]['shape']
    # Topological only terms
    if is_topological(J[i]) and is_topological(J[j]):
        pi *= concavity(J[i])
        pj *= concavity(J[j])
        pi *= J[i]['alpha']
        pj *= J[j]['alpha']
        pi *= J[i]['radius']
        pj *= J[j]['radius']

    # T only
    if J[i]['kind'] == 'T' and J[j]['kind'] == 'T':
        pi *= J[i]['split_gc']
        pj *= J[j]['split_gc']

    # if ((J[i]['kind'] == 'elbow' and J[j]['kind'] == 'null') or
    #     (J[j]['kind'] == 'elbow' and J[i]['kind'] == 'null')):
    #     pi *= J[i]['pLnull']
    #     pj *= J[j]['pLnull']
    # return to_proba(pi, pj), to_proba(pj, pi)

    if J[i]['kind'] == 'L' and J[j]['kind'] == 'null':
        return
    if J[i]['kind'] == 'T' and J[j]['kind'] == 'T':
        return T_classify(J, i, j, priors)
    if is_topological(J[i]) and is_topological(J[j]):
        return topo_classify(J, i, j, priors)
    return morpho_classify(J, i, j, priors)

def classify_junction(J, priors):
    m = len(J)
    P = [[] for i in range(m)]
    Kinds = [[] for i in range(m)]
    for i in range(m):
        for j in range(i+1, m):
            #best, p = classify(J, i, j, priors)
            pi, pj = classify(J, i, j, priors)
            #ind = 0 if best==i else 1
            P[i].append(pi)
            P[j].append(pj)
            #P[best].append(p)
            #p2 = 1 - p
            # if is_topological(J[i]) and is_topological(J[j]):
            #     pi, pj = topo_proba(J, i, j)
            # else:
            #     pi, pj = 0., 0.
            #Kinds[best].append('%s vs %s: %d, %.3f %.3f'%(J[i]['kind'], J[j]['kind'], ind, p, p2))
    Psum = [np.sum(row) if row else 0 for row in P]
    return np.argmax(Psum), Psum, P, Kinds
