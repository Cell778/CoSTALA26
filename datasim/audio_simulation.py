import json
import sys
from pathlib import Path

import argparse
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
from itertools import product
import scipy.signal as scysignal
from scipy import special as scyspecial
import pyroomacoustics as pra
from utilities import *


reg_type_dict = {
    'tikhonov': 'tikhonov',
    'open': 'soft',
    'rigid': 'hard'
    }
PROJECT_ROOT = Path(__file__).resolve().parents[1]
matlab_dir = PROJECT_ROOT / 'datasim' / 'dependencies'
material_database = PROJECT_ROOT / 'datasets' / 'material_absorption'
TAU_ROOM_PATHS = ('05_sa203', '06_sc203', '08_se203', '09_tb103')
TAU_ROOM_INDEX = {
    '01_bomb_shelter': 0,
    '02_gym': 1,
    '03_pb132': 2,
    '04_pc226': 3,
    '05_sa203': 4,
    '06_sc203': 5,
    '08_se203': 6,
    '09_tb103': 7,
    '10_tc352': 8,
}
CLOTHO_SPLITS = {
    'train': ('development', 'clotho_captions_development.csv'),
    'valid': ('validation', 'clotho_captions_validation.csv'),
    'test': ('evaluation', 'clotho_captions_evaluation.csv'),
}


def load_clotho_split(clotho_dir: Path, dataset_type: str):
    """Load one Clotho split from a user-provided dataset root."""
    audio_subdir, captions_filename = CLOTHO_SPLITS[dataset_type]
    clotho_dir = clotho_dir.expanduser()
    audio_dir = clotho_dir / audio_subdir
    captions_path = clotho_dir / captions_filename
    if not audio_dir.is_dir():
        raise FileNotFoundError(f'Clotho audio directory was not found: {audio_dir}')
    if not captions_path.is_file():
        raise FileNotFoundError(f'Clotho captions file was not found: {captions_path}')

    audiofiles = sorted(audio_dir.glob('*.wav'))
    if not audiofiles:
        raise FileNotFoundError(f'No .wav files were found in {audio_dir}')
    captions = pd.read_csv(captions_path).values
    return audiofiles, {row[0]: list(row[1:]) for row in captions}


def load_tau_srir_database(database_dir: Path):
    """Load TAU-SRIR FOA RIRs and their position metadata."""
    database_dir = database_dir.expanduser()
    rirdata_path = database_dir / 'rirdata.mat'
    if not rirdata_path.is_file():
        raise FileNotFoundError(
            f'TAU-SRIR DB metadata was not found: {rirdata_path}. '
            'Pass the TAU-SRIR DB root with --tau_srir_db.'
        )

    try:
        import mat73
        import scipy.io
    except ImportError as error:
        raise ImportError(
            'TAU-SRIR mode requires mat73 and scipy. '
            'Install them before using --srir_backend tau-srir.'
        ) from error

    print(f'Loading TAU-SRIR DB from {database_dir}...')
    rirdata = scipy.io.loadmat(rirdata_path)['rirdata']['room'][0][0]
    rirs = []
    for room_name in TAU_ROOM_PATHS:
        rir_path = database_dir / f'rirs_{room_name}.mat'
        if not rir_path.is_file():
            raise FileNotFoundError(f'TAU-SRIR FOA RIR file was not found: {rir_path}')
        print(f'Loading TAU-SRIR FOA RIRs for {room_name}.')
        rirs.append(mat73.loadmat(rir_path)['rirs']['foa'])
    return rirdata, rirs


class SRIRGenerator:
    """Spatial Room Impulse Response (SRIR) Generation. 
        Only support FOA (First Order Ambisonics) for now.

    """
    
    def __init__(self, fs=24000, radius=0.042, array_type='open', n_points=2048,
                 use_radial_filters=False):
        
        self.fs = fs
        self.radius = radius
        self.array_type = array_type
        self.n_points = n_points
        self.SH_order = 1   
        self.use_radial_filters = use_radial_filters

        # Microphone positions [n_mic, (azimuth, elevation)] in degree
        self.mic_pos_sph = np.array([[45, 35], [-45, -35], 
                                     [135, -35], [-135, 35]])
        self.mic_pos_cart = sph2cart(self.mic_pos_sph[:, 0], 
                                     self.mic_pos_sph[:, 1], self.radius)
        
        azi_rad = np.deg2rad(self.mic_pos_sph[:, 0])
        colat_rad = np.deg2rad(90 - self.mic_pos_sph[:, 1])
        self.SH_matrix = sh_matrix(N=1, azi=azi_rad, colat=colat_rad)
        
        self.bn = None
        if use_radial_filters:
            f = np.linspace(0, fs//2, self.n_points//2+1)
            k = 2 * np.pi * f / 343
            self.bn = get_sma_radial_filters(
                k=k, reg_type=reg_type_dict[array_type],
                r=radius, matlab_dir=str(matlab_dir))
        
        self.rir = None
        self.c = 343
    

    def compute_srir(self, room_dim, src_pos, rt60=None, 
                     mic_pos_center=None, method='hybrid', **kwargs):
        """Compute an SRIR from a given room parameters
            using pyroomacoustics.

        Parameters
        ----------
        room_dim : (3,) array_like
            Room dimensions in meters
        src_pos : (num_src, 3) array_like
            Source positions in meters
        rt60 : float,
            Desired RT60 in seconds
        mic_pos_center : (3,) array_like, optional
            Position of center of microphone array, 
            The default None, which means the center of room.
        method : str, {'ism', 'hybrid'}, optional
            Method of rir generator, by default 'hybrid', which
            means image source method and ray tracing are used.
        kwargs : dict
            Additional arguments for pyroomacoustics.ShoeBox

        Returns
        -------
        array_like, shape (num_mic, num_src, length)
            Generated SRIR.
        """        

        if mic_pos_center is None:
            mic_pos = self.mic_pos_cart.T + np.c_[room_dim]/2
        else:
            mic_pos = self.mic_pos_cart.T + np.c_[mic_pos_center]

        if rt60 is not None:
            # We invert Sabine's formula to obtain the parameters for the ISM simulator
            e_absorption, max_order = pra.inverse_sabine(rt60, room_dim)
            max_order = min(max_order, 50)
            if method == "ism":
                room = pra.ShoeBox(
                    p=room_dim, 
                    fs=self.fs, 
                    materials=pra.Material(e_absorption), 
                    max_order=max_order,)
            elif method == "hybrid":
                room = pra.ShoeBox(
                    p=room_dim,
                    fs=self.fs,
                    materials=pra.Material(e_absorption),
                    max_order=max_order,
                    ray_tracing=True,
                    air_absorption=True,)
        else:
            enable = method == 'hybrid'
            room = pra.ShoeBox(
            p=room_dim, fs=self.fs, 
            ray_tracing=enable, 
            air_absorption=enable, 
            **kwargs)
        
        for pos in src_pos:
            room.add_source(pos)
        room.add_microphone_array(mic_pos)
        try:
            room.compute_rir()
        except:
            print(rt60, room_dim, src_pos, mic_pos_center, method, kwargs)
            raise ValueError('RIR computation failed.')

        self.rir = room.rir
        self.c = room.c


    def simulate(self, src_pos_mic, src_signals):
        """Simulates the microphone signal at every microphone in the array
        
        """

        assert len(src_pos_mic) == len(src_signals), \
            "Number of source position and signals must be equal."
        assert self.rir is not None, "Room impulse response is not computed."

        def simulate_rigid_sph_array(src_pos, n_points, order=30):
            """Rigid spherical array response simulation.

            Parameters
            ----------
            src_pos : (num_src, 3) array_like
                Source positions in meters
            n_points : int
                Points of filter.
            order : int, optional
                Order of expension term, by default 30
                The expansion is limited to 30 terms which provide 
                    negligible modeling error up to 20 kHz.

            Returns
            -------
            h_mic: (num_src, num_mic, n_points) array_like
                Spherical array response.
            """

            src_pos = np.asarray(src_pos)
            c = 343

            # Compute the frequency-dependent part of the microphone responses
            f = np.linspace(0, self.fs//2, n_points//2+1)
            kr = 2 * np.pi * f / c * self.radius

            b_n = np.zeros((order+1, len(f)), dtype=np.complex128)
            for n in range(order+1):
                b_n[n] = mode_strength(n=n, kr=kr, sphere_type=self.array_type)
            temp = b_n
            temp[:, -1] = np.real(temp[:, -1])
            temp = np.concatenate((temp, temp[:,-2:0:-1].conj()), axis=1)
            b_nt = np.fft.fftshift(np.fft.ifft(temp, axis=1), axes=1).real

            # Compute angular-dependent part of the microphone responses
            # unit vectors of DOAs and microphones
            N_doa = len(src_pos)
            N_mic = len(self.mic_pos_cart)
            h_mic = np.zeros((n_points, N_mic, N_doa))
            H_mic = np.zeros((n_points//2+1, N_mic, N_doa), dtype=np.complex128)
            for i in range(N_doa):
                cosAngle = np.dot(
                    self.mic_pos_cart / self.radius, 
                    src_pos[i,:] / np.linalg.norm(src_pos[i,:]))
                P = np.zeros((order+1, N_mic))
                for n in range(order+1):
                    Pn = scyspecial.lpmv(0, n, cosAngle)
                    P[n, :] = (2*n+1) / (4 * np.pi) * Pn
                
                h_mic[:,:,i] = b_nt.T @ P
                H_mic[:,:,i] = b_n.T @ P

            return h_mic.transpose(2,1,0), H_mic.transpose(2,1,0)

        num_src = len(src_pos_mic)
        num_mic = len(self.rir)

        max_len_rir = np.array(
            [len(self.rir[i][j]) for i, j in product(range(num_mic), range(num_src))]
        ).max()
        f = lambda i: len(src_signals[i])
        max_sig_len = np.array([f(i) for i in range(num_src)]).max()
        num_points = int(max_len_rir) + int(max_sig_len) - 1
        if num_points % 2 == 1:
            num_points += 1
        # the array that will receive all the signals
        premix_signals = np.zeros((num_src, num_mic, num_points))
        # compute the signal at every microphone in the array
        for m in np.arange(num_mic):
            for s in np.arange(num_src):
                sig = src_signals[s]
                if sig is None:
                    continue
                h = self.rir[m][s]
                premix_signals[s, m, :len(sig) + len(h) - 1] += \
                    scysignal.fftconvolve(h, sig)

        if self.array_type == 'open':
            return np.sum(premix_signals, axis=0)
        elif self.array_type == 'rigid':
            h_mic, H_mic = simulate_rigid_sph_array(src_pos_mic, n_points=self.n_points)
            return scysignal.fftconvolve(premix_signals, h_mic, axes=-1).sum(axis=0)
        else:
            raise ValueError('Array type not supported.')
    

    def mic2foa(self, signal, norm='SN3D', SH_type='real'):
        """Encode a audio signal to first-order ambisonics format.

        Parameters
        ----------
        signal : (num_mic, num_samples), array_like
            The input audio signal.
        norm : str, {'N3D', 'SN3D'}, optional
            Normalization of the SH basis, by default 'SN3D'

        Returns
        -------
        Signal_hoa: (num_mic, num_samples), array_like
            The encoded signal.
        """        
        if SH_type not in ['real', 'complex']:
            raise ValueError('SH_type must be \'real\' or \'complex\'.')       
        
        def N3D_to_SN3D(F_nm, sh_axis=0):
            """Convert N3D (orthonormal) to SN3D (Schmidt semi-normalized) signals.

            Parameters
            ----------
            F_nm : ((N_sph+1)**2, S) numpy.ndarray
                Matrix of spherical harmonics coefficients of spherical function(S).
            sh_axis : int, optional
                SH axis. The default is 0.

            Returns
            -------
            F_nm : ((N_sph+1)**2, S) numpy.ndarray
                Matrix of spherical harmonics coefficients of spherical function(S).

            """
            assert(F_nm.ndim == 2)
            # Input SH order
            N = int(np.sqrt(F_nm.shape[sh_axis]) - 1)
            # 1/sqrt(2n+1) conversion factor
            n_norm = np.array([1/np.sqrt(2*n + 1) for n in range(N + 1)])
            # Broadcast
            n_norm = np.expand_dims(repeat_per_order(n_norm), axis=sh_axis-1)
            return n_norm * F_nm
        
        if SH_type == 'real':
            # The convention used here is also known as N3D-ACN (for SH_type='real').
            signal = self.SH_matrix.T @ signal
        elif SH_type == 'complex':
            raise NotImplementedError('Complex SH_type is not implemented yet.')

        if self.bn is None:
            if norm == 'SN3D':
                return N3D_to_SN3D(signal)
            if norm == 'N3D':
                return signal
            raise ValueError('Normalization type {} not supported'.format(norm))

        b_n, b_n_inv, b_n_inv_t = self.bn
        b_n_inv_t = np.repeat(b_n_inv_t, 2*np.arange(self.SH_order+1)+1, axis=0)
        signal_hoa = scysignal.fftconvolve(b_n_inv_t, signal, axes=-1)

        if norm == 'SN3D':
            return N3D_to_SN3D(signal_hoa)
        elif norm == 'N3D':
            return signal_hoa
        else:
            raise ValueError('Normalization type {} not supported'.format(norm))



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clotho_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--dataset_type', choices=tuple(CLOTHO_SPLITS), default='train')
    parser.add_argument(
        '--srir_backend', choices=('pyroomacoustics', 'tau-srir'),
        default='pyroomacoustics',
    )
    parser.add_argument('--tau_srir_db', type=Path, default=None)
    parser.add_argument('--use_radial_filters', action='store_true')
    args = parser.parse_args()

    dataset_type = args.dataset_type
    audiofiles, metadata = load_clotho_split(args.clotho_dir, dataset_type)
    tgt_dir = args.output_dir.expanduser() / 'audio' / dataset_type
    tgt_meta_dir = args.output_dir.expanduser() / 'metadata' / dataset_type
    tgt_dir.mkdir(parents=True, exist_ok=True)
    tgt_meta_dir.mkdir(parents=True, exist_ok=True)

    nb_pos_per_audio = 3
    tgt_sr = 24000
    rnd_generator = np.random.default_rng(seed=2025)
    srir_generator = None
    rirdata = None
    rirs = None

    if args.srir_backend == 'tau-srir':
        if args.use_radial_filters:
            raise ValueError('--use_radial_filters is only available with --srir_backend pyroomacoustics.')
        if args.tau_srir_db is None:
            raise ValueError('--tau_srir_db is required with --srir_backend tau-srir.')
        rirdata, rirs = load_tau_srir_database(args.tau_srir_db)
        ceilings, floors, walls = [], [], []
    else:
        absorption_table = pra.materials_data['absorption']
        ceilings = list(absorption_table['Ceiling absorbers'].keys())
        floors = list(absorption_table['Floor coverings'].keys()) + \
            ['concrete_floor', 'marble_floor'] * 8 + ['audience_floor', 'stage_floor'] * 3
        walls = list(absorption_table['Wall absorbers'].keys()) + \
            ['hard_surface', 'brickwork', 'brick_wall_rough', 'limestone_wall']
        if material_database.is_dir():
            ceilings += get_materials_absorption_database(material_database, 'ceiling')
            floors += get_materials_absorption_database(material_database, 'floor')
            walls += get_materials_absorption_database(material_database, 'wall')
        else:
            print(f'Custom material database not found at {material_database}; using built-in materials.')
        srir_generator = SRIRGenerator(
            fs=tgt_sr,
            radius=0.042,
            array_type='open',
            use_radial_filters=args.use_radial_filters,
        )

    def generate_spatial_audio(idx):
        audiofile = audiofiles[idx]
        fname = audiofile.stem
        audio, _ = librosa.load(audiofile, sr=tgt_sr)
        # Keep the original duration before any resampling or convolution.
        ori_audio_duration = float(sf.info(audiofile).duration)

        if args.srir_backend == 'tau-srir':
            room_idx = int(rnd_generator.integers(0, len(TAU_ROOM_PATHS)))
            room_name = TAU_ROOM_PATHS[room_idx]
            room_metadata_idx = TAU_ROOM_INDEX[room_name]
            n_traj, n_heights = rirdata[room_metadata_idx][0][3].shape
            traj_idx = int(rnd_generator.integers(0, n_traj))
            height_idx = int(rnd_generator.integers(0, n_heights))
            n_doas = int(rirdata[room_metadata_idx][0][3][traj_idx][height_idx].item())
            if n_doas < nb_pos_per_audio:
                raise ValueError(f'TAU-SRIR selection only has {n_doas} DOAs; need {nb_pos_per_audio}.')

            boundaries = np.linspace(0, n_doas, nb_pos_per_audio + 1, dtype=int)
            for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                doa_idx = int(rnd_generator.integers(start, end))
                x, y, z = rirdata[room_metadata_idx][0][2][traj_idx][height_idx][0][doa_idx]
                azi, ele, r = cart2sph(x, y, z).squeeze()
                rir = rirs[room_idx][traj_idx][height_idx][..., doa_idx]
                signal = scysignal.fftconvolve(rir.T, audio[None], axes=-1)
                sf.write(tgt_dir / f'{fname}_{i}.flac', signal.T, tgt_sr)
                meta_json = {
                    'ori_audiofile': audiofile.name,
                    'caption': metadata[audiofile.name],
                    'ori_audio_duration': ori_audio_duration,
                    'azi': float(azi),
                    'ele': float(ele),
                    'r': float(r),
                    'tau_room': room_name,
                    'room_idx': room_idx,
                    'traj_idx': traj_idx,
                    'height_idx': height_idx,
                    'doa_idx': doa_idx,
                    'srir_backend': 'tau-srir',
                }
                with open(tgt_meta_dir / f'{fname}_{i}.json', 'w') as f:
                    json.dump(meta_json, f, indent=4)
            return

        ceiling = ceilings[int(rnd_generator.integers(0, len(ceilings)))]
        floor = floors[int(rnd_generator.integers(0, len(floors)))]
        wall = [walls[int(rnd_generator.integers(0, len(walls)))] for _ in range(4)]
        materials = pra.make_materials(
            ceiling=ceiling, floor=floor, east=wall[0], west=wall[1],
            north=wall[2], south=wall[3],
        )
        room_size = np.array([
            rnd_generator.uniform(4., 20.),
            rnd_generator.uniform(4., 20.),
            rnd_generator.uniform(3., 10.),
        ])
        mic_pos = room_size * rnd_generator.uniform(0.4, 0.6)
        directions = rnd_generator.choice(list(range(0, 360, 45)), size=nb_pos_per_audio, replace=False)
        for i, direction in enumerate(directions):
            azi = direction - 180 + rnd_generator.uniform(-22.5, 22.5)
            if azi < -180:
                azi += 360
            ele = rnd_generator.uniform(-45, 45)
            while True:
                r = rnd_generator.uniform(1., max(room_size) / 2)
                src_pos = sph2cart(azi, ele, r).squeeze() + mic_pos
                if np.all(src_pos < room_size - 0.5) and np.all(src_pos > 0.5):
                    break

            srir_generator.compute_srir(
                room_dim=room_size,
                src_pos=src_pos[None],
                mic_pos_center=mic_pos,
                materials=materials,
                max_order=100,
            )
            signal = srir_generator.simulate((src_pos - mic_pos)[None], audio[None])
            signal = srir_generator.mic2foa(signal)[:, :len(audio)]
            sf.write(tgt_dir / f'{fname}_{i}.flac', signal.T, tgt_sr)
            meta_json = {
                'ori_audiofile': audiofile.name,
                'caption': metadata[audiofile.name],
                'ori_audio_duration': ori_audio_duration,
                'rt60': pra.experimental.measure_rt60(srir_generator.rir[0][0], fs=tgt_sr, decay_db=60),
                'rt20': pra.experimental.measure_rt60(srir_generator.rir[0][0], fs=tgt_sr, decay_db=20),
                'rt30': pra.experimental.measure_rt60(srir_generator.rir[0][0], fs=tgt_sr, decay_db=30),
                'azi': float(azi),
                'ele': float(ele),
                'r': float(r),
                'room_dim': room_size.tolist(),
                'mic_pos': mic_pos.tolist(),
                'ceiling': str(ceiling),
                'floor': str(floor),
                'walls': [str(item) for item in wall],
                'srir_backend': 'pyroomacoustics',
            }
            with open(tgt_meta_dir / f'{fname}_{i}.json', 'w') as f:
                json.dump(meta_json, f, indent=4)

    from tqdm import tqdm
    for idx in tqdm(range(len(audiofiles)), desc=f'Processing Clotho {dataset_type}'):
        generate_spatial_audio(idx)


if __name__ == '__main__':
    main()
