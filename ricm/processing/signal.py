import numpy as np
from scipy.signal import find_peaks

def normalize_signal(sig):
    """
    Helper function; normalize array to the range [0,1] using min-max scaling.

    Parameters
    ----------
    sig: array_like

    Returns
    -------
    normalized_a: ndarray
        Normalized array with values in the range [0,1]
    """
    sig_normalized = (sig - np.min(sig)) / (np.max(sig) - np.min(sig))
    return sig_normalized

def process_signal_auto(signal, epsilon=1e-8):
    """
    Automatically normalize a signal to [0,1] locally, using piecewise extrema based scaling.
    Signal is split into consecutive segments between detected local extrema (peaks and valleys).
    Each sigment is normalized. Enpoitns are treated as extrema to ensure full coverage.
    The function may prune early extrema near index 0 if the first value is followed by extrema
    with too small amplitude change, to avoud unstable normalization.

    Parameters
    ----------
    signal: array_like
        Input 1D signal to be normalized
    epsilon: float, optional
        Prvent division by zero

    Returns
    -------
    final_signal: ndarray
        Piecewise normalized signal 
    peaks: ndarray
        Indices of detected local maxima (peaks)
    valleys: ndarray
        Indices of detected local minima (valleys)
    """

    branch0_min_delta=0.2
    # Detect local max
    peaks, _ = find_peaks(signal)
    # Detect local min (by signal inversion)
    valleys, _ = find_peaks(-signal)

    # Include boundary points
    n=len(signal)
    if 0 not in peaks and 0 not in valleys:
        if signal[0] >= signal[1]:
            peaks = np.insert(peaks, 0, 0)
        else:
            valleys = np.insert(valleys, 0, 0)

    if (n-1) not in peaks and (n-1) not in valleys:
        if signal[-1] >= signal[-2]:
            peaks = np.append(peaks, (n-1))
        else:
            valleys = np.append(valleys, len(signal) - 1)

    # Sort list when merging peaks and valleys
    extrema_indices = np.sort(np.concatenate((peaks, valleys)))
    
    if len(extrema_indices)>=2 and extrema_indices[0]==0:
        diffs=np.abs(signal[extrema_indices[1:]]-signal[0])
        rel_idx=np.argmax(diffs>= branch0_min_delta) if np.any(diffs>=branch0_min_delta) else None
        if rel_idx is not None:
            abs_pos=1+rel_idx
            if abs_pos>1:
                keep_mask=np.ones_like(extrema_indices,dtype=bool)
                keep_mask[1:abs_pos]=False
                extrema_indices=extrema_indices[keep_mask]
    
    final_signal = np.array(signal,dtype=float,copy=True)
    # Normalized each segment between consecutive extrema
    # Don't include the right endpoint in the current segment (except for the last segment)
    for i in range(len(extrema_indices) - 1):
        start_idx = extrema_indices[i]
        end_idx = extrema_indices[i + 1]
        
        if i < len(extrema_indices) - 2:
            segment = signal[start_idx:end_idx]  # exclude right endpoint
            normalized_segment = (segment - np.min(segment)) / (np.max(segment) - np.min(segment) + epsilon)
            final_signal[start_idx:end_idx] = normalized_segment
        else:
            # Last segment: include endpoint
            segment = signal[start_idx:end_idx + 1]
            normalized_segment = (segment - np.min(segment)) / (np.max(segment) - np.min(segment) + epsilon)
            final_signal[start_idx:end_idx + 1] = normalized_segment
    """
    for i in range(len(extrema_indices) - 1):
        start_idx = extrema_indices[i]
        end_idx = extrema_indices[i + 1]

        # Skip short intervals to avoid unstable normalization
        if end_idx - start_idx < 2:
            continue  
        # Take a single interval
        segment = signal[start_idx:end_idx + 1]
        
        # Normalize the interval to [0, 1]
        normalized_segment = (segment - np.min(segment)) / (np.max(segment) - np.min(segment) + epsilon)
        # Save normalized signal
        final_signal[start_idx:end_idx + 1] = normalized_segment
        """
    return final_signal, peaks, valleys