"""Small numerical smoke test, independent of the research data."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / 'code'))
from setport import fitset, pred, tfit, quick
import numpy as np

def sample(rng, board='G0'):
    # Synthetic PSD increments only. These are not field simulation results.
    Z = rng.normal(size=(4,18,24))
    X = Z @ Z.transpose(0,2,1) * 1.e-4
    f = rng.uniform(0.4,1.1,4)
    dx = X - X.mean(0)
    slope = 1.04 if board == 'G0' else 1.05
    Y = (slope + .01*f[0]) * X.mean(0) + 1.02 * dx
    return dict(x=X, y=Y, feat=f, board=board)

def main():
    rng = np.random.default_rng(14)
    source = [sample(rng) for _ in range(17)]
    target = [sample(rng,'G2') for _ in range(4)]
    T = tfit(source[:1], 'group')
    for name, model, board in [
        ('Separate',fitset(source,T),'G0'),
        ('Joint',fitset(source+target,T,diffshape='all',dreg=.01),'G2')]:
        d = sample(rng,board)
        inputs = {k:d[k] for k in ('x','feat','board')}
        y, shift = pred(inputs,model)
        rev,_ = pred(dict(inputs,x=inputs['x'][::-1]), model)
        sub,_ = pred(dict(inputs,x=inputs['x'][:2]), model)
        np.testing.assert_allclose(rev[::-1],y,atol=1.e-12)
        np.testing.assert_allclose(sub[1]-sub[0], y[1]-y[0],atol=1.e-12)
        np.testing.assert_allclose(y,y.transpose(0,2,1),atol=1.e-12)
        assert np.linalg.eigvalsh(y).min() > -1.e-12
        print(name, 'synthetic response and difference errors (%)', 100*np.array(quick(d,y)))
    print('PASS: synthetic example, symmetry, PSD, view ordering and shared differences')

if __name__ == '__main__':
    main()
