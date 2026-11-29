"""Numerical-only checkpoint contract. Shared preprocessing helpers are unchanged."""
from pathlib import Path
import hashlib
import importlib.metadata
from contextlib import contextmanager

import numpy as np
import torch
from neuralop.models import FNO
from inspect_processed_data import MaskedMSELoss, provide_normalizer

FEATURES = ['temperature_c', 'dewpoint_c', 'humidity_pct', 'wind_speed_mps', 'pressure_hpa']
LOSS = MaskedMSELoss()
FORMAT = 'weather550-numerical-v1'


def configure_precision():
    """Numerical training uses IEEE FP32, matching CPU inference rather than TF32."""
    torch.backends.cuda.matmul.fp32_precision='ieee'
    torch.backends.cudnn.conv.fp32_precision='ieee'


@contextmanager
def inference_precision():
    # Restore process settings so a future consumer does not change GOES policy.
    matmul=torch.backends.cuda.matmul.fp32_precision
    convolution=torch.backends.cudnn.conv.fp32_precision
    configure_precision()
    try:
        yield
    finally:
        torch.backends.cuda.matmul.fp32_precision=matmul
        torch.backends.cudnn.conv.fp32_precision=convolution


def utc_seconds(values):
    values = np.asarray(values).astype(str)
    if not np.char.endswith(values, 'Z').all():
        raise ValueError('Source timestamps must explicitly use UTC (Z)')
    return np.char.rstrip(values, 'Z').astype('datetime64[s]')


def interleave(values, masks):
    """History-major, feature-major, then value/mask; no stored NPZ changes."""
    values = torch.as_tensor(values, dtype=torch.float32)
    masks = torch.as_tensor(masks, dtype=torch.float32)
    return torch.stack((values, masks), dim=2).flatten(1, 2)


def check_interleaved(x, channels):
    if x.ndim != 4 or x.shape[1:] != (channels, 32, 32):
        raise ValueError(f'Expected (N,{channels},32,32), got {tuple(x.shape)}')
    masks = x[:, 1::2]
    if not torch.all((masks == 0) | (masks == 1)):
        raise ValueError('Validity channels must be binary')
    if not torch.isfinite(x).all():
        raise ValueError('Inputs must be finite, with zero placeholders for missing values')
    if torch.any(x[:, 0::2][masks == 0] != 0):
        raise ValueError('Missing values must have zero placeholders')


def load_data(filename):
    """Reject unreviewed schema/feature changes rather than coercing their channels."""
    with np.load(filename, allow_pickle=False) as d:
        required = {'X_numerical', 'X_num_mask', 'Y_rain_mm', 'Y_rain_mask',
                    'feature_names', 'forecast_horizons_hours', 'issuance_times_utc',
                    'rain_valid_end_times_utc', 'precip_episode_ids', 'lat_grid', 'lon_grid',
                    'goes_available_times_utc', 'latest_station_observation_times_utc',
                    'observation_latency_minutes'}
        missing = required - set(d.files)
        if missing:
            raise ValueError(f'Unverified dataset schema: missing {sorted(missing)}')
        if d['feature_names'].tolist() != FEATURES or d['forecast_horizons_hours'].tolist() != [1, 3]:
            raise ValueError('Unverified feature order or forecast horizons')
        times = utc_seconds(d['issuance_times_utc'])
        n = len(times)
        if not n or np.isnat(times).any() or np.any(np.diff(times) <= np.timedelta64(0, 's')):
            raise ValueError('Issuances must be finite, unique and chronological')
        for name, shape in [('X_numerical', (n,3,5,32,32)), ('X_num_mask', (n,3,5,32,32)),
                            ('Y_rain_mm', (n,2,32,32)), ('Y_rain_mask', (n,2,32,32)),
                            ('rain_valid_end_times_utc', (n,2)), ('precip_episode_ids', (n,)),
                            ('goes_available_times_utc', (n,3)),
                            ('latest_station_observation_times_utc', (n,3)),
                            ('lat_grid', (32,32)), ('lon_grid', (32,32))]:
            if d[name].shape != shape:
                raise ValueError(f'Unverified shape for {name}: {d[name].shape}, expected {shape}')
        expected = times[:,None] + np.array([1,3])*np.timedelta64(1,'h')
        if not np.array_equal(utc_seconds(d['rain_valid_end_times_utc']), expected):
            raise ValueError('Rainfall horizons do not match issuance timestamps')
        ticks = times[:,None] + np.array([-2,-1,0])*np.timedelta64(1,'h')
        for name, delay in [('goes_available_times_utc', 0),
                            ('latest_station_observation_times_utc', int(d['observation_latency_minutes']))]:
            available = utc_seconds(d[name]) + delay*np.timedelta64(1,'m')
            if np.isnat(available).any() or np.any(available > ticks):
                raise ValueError(f'Noncausal input availability: {name}')
        x = interleave(d['X_numerical'].reshape(n,15,32,32), d['X_num_mask'].reshape(n,15,32,32))
        y = interleave(d['Y_rain_mm'], d['Y_rain_mask'])
        check_interleaved(x,30); check_interleaved(y,4)
        if torch.any(y[:,0::2] < 0):
            raise ValueError('Observed rainfall must be nonnegative mm')
        with Path(filename).open('rb') as source:
            checksum = hashlib.file_digest(source, 'sha256').hexdigest()
        info = {'schema': FORMAT, 'sha256': checksum,
                'feature_names': FEATURES, 'horizons_hours': [1,3], 'units': 'mm',
                'feature_units':['degC','degC','percent','m/s','hPa'], 'history_hours':[-2,-1,0],
                'input_channel_order':[f't{h:+d}h.{feature}.{kind}' for h in [-2,-1,0]
                    for feature in FEATURES for kind in ['value','valid']],
                'output_channel_order':['rain_+1h_mm','valid_+1h','rain_+3h_mm','valid_+3h'],
                'times': d['issuance_times_utc'].tolist(), 'episodes': d['precip_episode_ids'].tolist(),
                'shapes': {'x': list(x.shape), 'y': list(y.shape)},
                'observation_latency_minutes': int(d['observation_latency_minutes'])}
    return x, y, info


class InterleavedNormalizer(torch.nn.Module):
    """Use shared training-fitted statistics, without transforming masks or missing zeros."""
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer('mean', mean.detach().clone())
        self.register_buffer('scale', scale.detach().clone())

    @classmethod
    def fit(cls, x):
        # Same statistics as the team's helper; never call this on validation/test data.
        check_interleaved(x, x.shape[1])
        fitted = provide_normalizer([{'x': row} for row in x], 'x', x.shape[1])
        mean, std = fitted.mean[:,0::2], fitted.std[:,0::2]
        # A constant training channel has no estimated variance. Unit scale avoids
        # amplifying tiny roundoff or held-out deviations by ~1e6.
        scale = torch.where(std > 1e-5, std + fitted.eps, torch.ones_like(std))
        return cls(mean, scale)

    def transform(self, x):
        out = x.clone()
        out[:,0::2] = torch.where(x[:,1::2] > .5, (x[:,0::2]-self.mean)/self.scale, 0.)
        return out

    def inverse_transform(self, x):
        # Predicted mask channels are unsupervised; they must not gate predictions.
        out = x.clone()
        out[:,0::2] = x[:,0::2]*self.scale+self.mean
        return out


def calc_error(*, y, y_pred):
    """Ground-truth validity only. Both tensors must already use the same units."""
    if not torch.any(y[:,1::2] > .5):
        raise ValueError('Cannot score a target with no valid rainfall cells')
    return LOSS(y_pred=y_pred, y=y)


def physical_metrics(y, prediction):
    result = {}
    for name, a, b in [('all',y,prediction), ('+1h',y[:,:2],prediction[:,:2]),
                       ('+3h',y[:,2:],prediction[:,2:])]:
        mse = calc_error(y=a,y_pred=b).item()
        baseline = calc_error(y=a,y_pred=torch.zeros_like(b)).item()
        valid=a[:,1::2]>.5
        observed=a[:,0::2][valid]; predicted=b[:,0::2][valid]
        event_metrics={}
        for threshold in [.1,1.,5.]:
            actual=observed>=threshold; forecast=predicted>=threshold
            hits=int((actual&forecast).sum()); misses=int((actual&~forecast).sum())
            false=int((~actual&forecast).sum())
            ratio=lambda numerator,denominator: numerator/denominator if denominator else None
            event_metrics[str(threshold)]={'hits':hits,'misses':misses,'false_alarms':false,
                'csi':ratio(hits,hits+misses+false),'precision':ratio(hits,hits+false),
                'recall':ratio(hits,hits+misses)}
        result[name] = {'mse_mm2': mse, 'rmse_mm': mse**.5, 'zero_mse_mm2': baseline,
                        'zero_rmse_mm': baseline**.5, 'valid_cells': int(valid.sum()),
                        'mae_mm':float((predicted-observed).abs().mean()),
                        'zero_mae_mm':float(observed.abs().mean()),
                        'event_thresholds_mm_per_hour':event_metrics}
    return result


def save_predictor(filename, model, in_norm, out_norm, config, metadata, optimizer=None, scheduler=None):
    """One self-contained tensor/primitive bundle; never infer missing statistics."""
    filename = Path(filename); filename.parent.mkdir(parents=True, exist_ok=True)
    # NeuralOperator adds callable-bearing _metadata to state_dict. Our explicit
    # primitive config replaces it, so this bundle supports weights_only=True.
    weights = {key:value for key,value in model.state_dict().items() if key != '_metadata'}
    payload = {'format': FORMAT, 'model_config': config, 'model_state': weights,
               'input_normalizer': in_norm.state_dict(), 'output_normalizer': out_norm.state_dict(),
               'metadata': metadata, 'versions': {k: importlib.metadata.version(k)
                   for k in ['torch','neuraloperator','numpy']}}
    payload['precision_policy']={'inference':'ieee',
        'training_cuda_matmul':torch.backends.cuda.matmul.fp32_precision,
        'training_cudnn_convolution':torch.backends.cudnn.conv.fp32_precision}
    if optimizer is not None: payload['optimizer_state'] = optimizer.state_dict()
    if scheduler is not None: payload['scheduler_state'] = scheduler.state_dict()
    temporary = filename.with_suffix(filename.suffix+'.part')
    torch.save(payload, temporary); temporary.replace(filename)


class NumericalPredictor:
    def __init__(self, model, in_norm, out_norm, metadata):
        self.model, self.in_norm, self.out_norm, self.metadata = model.eval(), in_norm, out_norm, metadata

    @classmethod
    def load(cls, filename, device='cpu'):
        state = torch.load(filename, map_location=device, weights_only=True)
        if state.get('format') != FORMAT:
            raise ValueError('Legacy/unverified checkpoint: fitted numerical preprocessing is required')
        if state['versions']['neuraloperator'] != importlib.metadata.version('neuraloperator'):
            raise ValueError('NeuralOperator version differs from the saved inference configuration')
        model = FNO(**state['model_config']).to(device)
        model.load_state_dict(state['model_state'])
        norms = [InterleavedNormalizer(state[k]['mean'],state[k]['scale']).to(device)
                 for k in ['input_normalizer','output_normalizer']]
        return cls(model,*norms,state['metadata'])

    @torch.no_grad()
    def predict_interleaved(self, x, channels):
        """Shared physical-unit forward path for declared interleaved contracts."""
        check_interleaved(x,channels)
        x = x.to(next(self.model.parameters()).device)
        with inference_precision():
            normalized = self.model(self.in_norm.transform(x))
        physical = self.out_norm.inverse_transform(normalized)
        if physical.shape != (len(x),4,32,32) or not torch.isfinite(physical).all():
            raise FloatingPointError('Forecast output must be finite (N,4,32,32)')
        return normalized,physical

    @torch.no_grad()
    def predict(self, x):
        normalized,physical=self.predict_interleaved(x,30)
        x=x.to(physical.device)
        count = (x[:,1::2]>.5).sum(1,keepdim=True)
        valid=(count>0).expand(-1,2,-1,-1)
        overlay=interleave(torch.where(valid,physical[:,0::2],0.),valid)
        return {'rain_mm':physical[:,0::2], 'normalized_interleaved':normalized,
                'physical_interleaved':physical, 'valid':valid, 'overlay_interleaved':overlay,
                'input_support_count':count, 'horizons_hours':[1,3],
                'validity_rule':'any valid historical numerical feature at the pixel; finite output required',
                'validity_rule_validated':False,
                'learned_mask_channels_used':False}
