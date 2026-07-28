import os
import cv2
import glob
import hashlib
import torch
import random

import numpy as np


class SceneMemoryLaneBatchSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        scene_tokens,
        window_positions,
        batch_size,
        drop_last=False,
        shuffle=True,
        seed=0,
    ):
        if batch_size <= 0:
            raise ValueError(f'batch_size must be positive, got {batch_size}')
        if len(scene_tokens) != len(window_positions):
            raise ValueError(
                'scene_tokens and window_positions must have the same length, '
                f'got {len(scene_tokens)} and {len(window_positions)}'
            )
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

        scene_to_indices = {}
        for idx, (token, position) in enumerate(zip(scene_tokens, window_positions)):
            scene_to_indices.setdefault(token, []).append((int(position), idx))

        self.scenes_by_length = {}
        self.scene_to_indices = {}
        for token, positioned_indices in scene_to_indices.items():
            positioned_indices.sort(key=lambda item: item[0])
            positions = [position for position, _ in positioned_indices]
            expected_positions = list(range(len(positioned_indices)))
            if positions != expected_positions:
                raise ValueError(
                    f'scene {token!r} window positions must start from 0 and increase consecutively, '
                    f'but got {positions}'
                )
            indices = [idx for _, idx in positioned_indices]
            self.scene_to_indices[token] = indices
            self.scenes_by_length.setdefault(len(indices), []).append(token)

        for scene_length in self.scenes_by_length:
            self.scenes_by_length[scene_length].sort()

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _lane_groups(self):
        rng = random.Random(self.seed + self.epoch)
        for scene_length in sorted(self.scenes_by_length):
            scene_tokens = list(self.scenes_by_length[scene_length])
            if self.shuffle:
                rng.shuffle(scene_tokens)
            for start in range(0, len(scene_tokens), self.batch_size):
                lane_group = scene_tokens[start:start + self.batch_size]
                if len(lane_group) < self.batch_size and self.drop_last:
                    continue
                yield scene_length, lane_group


    def __iter__(self):
        for scene_length, lane_group in self._lane_groups():
            for position in range(scene_length):
                yield [self.scene_to_indices[token][position] for token in lane_group]

    def __len__(self):
        return sum(scene_length for scene_length, _ in self._lane_groups())


class SceneSequentialBatchSampler(SceneMemoryLaneBatchSampler):
    def __init__(self, scene_tokens, batch_size, drop_last=False):
        scene_counts = {}
        window_positions = []
        for scene_token in scene_tokens:
            position = scene_counts.get(scene_token, 0)
            window_positions.append(position)
            scene_counts[scene_token] = position + 1
        super().__init__(
            scene_tokens=scene_tokens,
            window_positions=window_positions,
            batch_size=batch_size,
            drop_last=drop_last,
            shuffle=False,
        )


def get_dataset(config, type):
    data = REDS_Dataset(config, type=type)

    if type == 'train':
        use_sequential_memory = getattr(config, 'memory_train_mode', 'off') == 'sequential_epoch'
        if use_sequential_memory:
            scene_batch_size = int(getattr(config, 'batch_size', 1))
            batch_sampler = SceneMemoryLaneBatchSampler(
                scene_tokens=data.scene_tokens,
                window_positions=data.window_positions,
                batch_size=scene_batch_size,
                drop_last=False,
                shuffle=True,
                seed=int(getattr(config, 'seed', 0)),
            )
            data_loader = torch.utils.data.DataLoader(
                data,
                batch_sampler=batch_sampler,
                num_workers=int(config.nThreads),
                pin_memory=True,
            )
        else:
            data_loader = torch.utils.data.DataLoader(
                data,
                batch_size=config.batch_size,
                drop_last=True,
                shuffle=True,
                num_workers=int(config.nThreads),
                pin_memory=True,
            )
    elif type == 'val':
        data_loader = torch.utils.data.DataLoader(data, batch_size=1, drop_last=False, shuffle=False, num_workers=int(config.nThreads), pin_memory=True)
    elif type == 'test':
        data_loader = torch.utils.data.DataLoader(data, batch_size=1, drop_last=False, shuffle=False, num_workers=int(config.nThreads), pin_memory=True)
    else:
        raise NotImplementedError('not implemented for this mode: {}!'.format(type))

    return data_loader


class REDS_Dataset:
    def __init__(self, config, type):
        self.config = config
        self.type = type
        self.num_seq = self.config.num_seq
        self.epoch = 0
        self.return_scene_token_train = (self.type == 'train' and getattr(self.config, 'memory_train_mode', 'off') == 'sequential_epoch')
        self.return_scene_token_val = (self.type == 'val' and getattr(self.config, 'memory_eval_mode', 'off') == 'sequential')
        self.return_scene_token_test = (self.type == 'test' and getattr(self.config, 'memory_eval_mode', 'off') == 'sequential')

        bath_path = None
        if type == 'train':
            bath_path = os.path.join(config.dataset_path, 'train_blur_bicubic')
        if type == 'val':
            bath_path = os.path.join(config.dataset_path, 'val_blur_bicubic')
        if type == 'test':
            bath_path = os.path.join(config.dataset_path, 'val_blur_bicubic')

        self.seq_path = self.get_seq_path(bath_path) # [[0,1,2], [1,2,3], [2,3,4]..., [98,99,100]]
        self.scene_tokens = [self.get_scene_token(paths) for paths in self.seq_path]
        scene_window_counts = {}
        self.window_positions = []
        for scene_token in self.scene_tokens:
            position = scene_window_counts.get(scene_token, 0)
            self.window_positions.append(position)
            scene_window_counts[scene_token] = position + 1
        self.num_data = len(self.seq_path)

        print(f'num {type} dataset: {self.num_data}')

    def __getitem__(self, idx):
        # input
        lr_blur_path = self.seq_path[idx]
        lr_blur_seq = [cv2.imread(path) for path in lr_blur_path]
        lr_blur_seq = np.stack(lr_blur_seq, axis=0)

        if self.type == 'train' or self.type == 'val':
            # for TA loss
            lr_sharp_path = [os.path.normpath(path.replace('blur', 'sharp')) for path in lr_blur_path]
            lr_sharp_seq = [cv2.imread(path) for path in lr_sharp_path]
            lr_sharp_seq = np.stack(lr_sharp_seq, axis=0)

            # GT
            hr_sharp_path = [os.path.normpath(path.replace('blur_bicubic', 'sharp').replace('X4', '')) for path in lr_blur_path]
            hr_sharp_seq = [cv2.imread(path) for path in hr_sharp_path]
            hr_sharp_seq = np.stack(hr_sharp_seq, axis=0)

            # RAFT pseudo-GT optical flow
            flow = []
            img_c_name = os.path.basename(lr_blur_path[self.num_seq // 2]).replace('.png', '')  # 中间帧文件名
            for i in range(self.num_seq):
                if i == self.num_seq // 2:
                    flow.append(np.zeros_like(flow[0]))
                    continue
                filename = os.path.normpath(lr_blur_path[i].replace("blur", "flow"))
                img_name = os.path.basename(lr_blur_path[i].replace('.png', ''))
                temp = np.load(f'{filename.replace(img_name + ".png", img_c_name + "_" + img_name)}.npy')
                flow.append(temp)
            flow = np.stack(flow, axis=0)

        if self.type == 'train':
            if self.return_scene_token_train:
                scene_token = self.get_scene_token(lr_blur_path)
                plan = self._sample_augmentation_plan(
                    scene_token,
                    image_height=lr_blur_seq.shape[1],
                    image_width=lr_blur_seq.shape[2],
                )
                lr_blur_seq, hr_sharp_seq, lr_sharp_seq, flow = self.apply_train_augmentation(
                    lr_blur_seq, hr_sharp_seq, lr_sharp_seq, flow, plan
                )
                return (
                    self.np2tensor(lr_blur_seq),
                    self.np2tensor(hr_sharp_seq),
                    self.np2tensor(lr_sharp_seq),
                    self.flow2tensor(flow),
                    scene_token,
                    self.window_positions[idx],
                )
            lr_blur_seq, hr_sharp_seq, lr_sharp_seq, flow = self.get_random_patch(
                lr_blur_seq, hr_sharp_seq, lr_sharp_seq, flow
            )
            lr_blur_seq, hr_sharp_seq, lr_sharp_seq, flow = self.augment(
                lr_blur_seq, hr_sharp_seq, lr_sharp_seq, flow
            )
            return self.np2tensor(lr_blur_seq), self.np2tensor(hr_sharp_seq), self.np2tensor(lr_sharp_seq), self.flow2tensor(flow)

        if self.type == 'val':
            if self.return_scene_token_val:
                scene_token = self.get_scene_token(lr_blur_path)
                return self.np2tensor(lr_blur_seq), self.np2tensor(hr_sharp_seq), self.np2tensor(lr_sharp_seq), self.flow2tensor(flow), scene_token
            return self.np2tensor(lr_blur_seq), self.np2tensor(hr_sharp_seq), self.np2tensor(lr_sharp_seq), self.flow2tensor(flow)

        if self.type == 'test':
            filename = lr_blur_path[self.num_seq // 2]
            if self.return_scene_token_test:
                scene_token = self.get_scene_token(lr_blur_path)
                return self.np2tensor(lr_blur_seq), filename, scene_token
            return self.np2tensor(lr_blur_seq), filename

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _scene_augmentation_seed(self, scene_token):
        seed_text = f'{int(getattr(self.config, "seed", 0))}:{self.epoch}:{scene_token}'
        digest = hashlib.sha256(seed_text.encode('utf-8')).digest()
        return int.from_bytes(digest[:8], byteorder='big', signed=False)

    def _sample_augmentation_plan(self, scene_token, image_height, image_width):
        tp = int(self.config.patch_size)
        ip = tp // int(self.config.scale)
        if image_height < ip or image_width < ip:
            raise ValueError(
                f'LR patch {ip}x{ip} exceeds image size {image_height}x{image_width}'
            )
        rng = random.Random(self._scene_augmentation_seed(scene_token))
        return {
            'ix': rng.randrange(0, image_width - ip + 1),
            'iy': rng.randrange(0, image_height - ip + 1),
            'horizontal_flip': rng.random() < 0.5,
            'vertical_flip': rng.random() < 0.5,
        }

    def apply_train_augmentation(self, lr_blur_seq, hr_sharp_seq, lr_sharp_seq, flow, plan):
        lr_blur_seq, hr_sharp_seq, lr_sharp_seq, flow = self.get_random_patch(
            lr_blur_seq,
            hr_sharp_seq,
            lr_sharp_seq,
            flow,
            crop_position=(plan['ix'], plan['iy']),
        )
        return self.augment(
            lr_blur_seq,
            hr_sharp_seq,
            lr_sharp_seq,
            flow,
            horizontal_flip=plan['horizontal_flip'],
            vertical_flip=plan['vertical_flip'],
        )

    def get_random_patch(self, lr_blur_seq, hr_sharp_seq, lr_sharp_seq, flow, crop_position=None):
        ih, iw, c = lr_blur_seq[0].shape

        tp = self.config.patch_size   # patch_size = 256
        ip = tp // self.config.scale  # ip = 64 scale = 4
        if crop_position is None:
            ix = random.randrange(0, iw - ip + 1)
            iy = random.randrange(0, ih - ip + 1)
        else:
            ix, iy = crop_position
            if not (0 <= ix <= iw - ip and 0 <= iy <= ih - ip):
                raise ValueError(
                    f'crop position {(ix, iy)} is invalid for image {(ih, iw)} and patch {ip}'
                )
        (tx, ty) = (self.config.scale * ix, self.config.scale * iy)

        lr_blur_seq = lr_blur_seq[:, iy:iy + ip, ix:ix + ip, :]  # lr_patch = 64*64
        hr_sharp_seq = hr_sharp_seq[:, ty:ty + tp, tx:tx + tp, :] # hr_patch = 256*256
        lr_sharp_seq = lr_sharp_seq[:, iy:iy + ip, ix:ix + ip, :]
        flow = flow[:, iy:iy + ip, ix:ix + ip, :]   # flow_patch = 64*64

        return lr_blur_seq, hr_sharp_seq, lr_sharp_seq, flow

    def augment(
        self,
        lr_blur_seq,
        hr_sharp_seq,
        lr_sharp_seq,
        flow,
        horizontal_flip=None,
        vertical_flip=None,
    ):
        if horizontal_flip is None:
            horizontal_flip = random.random() < 0.5
        if vertical_flip is None:
            vertical_flip = random.random() < 0.5

        # random horizontal flip
        if horizontal_flip:
            lr_blur_seq = lr_blur_seq[:, :, ::-1, :]
            hr_sharp_seq = hr_sharp_seq[:, :, ::-1, :]
            lr_sharp_seq = lr_sharp_seq[:, :, ::-1, :]
            flow = flow[:, :, ::-1, :]
            flow[:, :, :, 0] *= -1

        # random vertical flip
        if vertical_flip:
            lr_blur_seq = lr_blur_seq[:, ::-1, :, :]
            hr_sharp_seq = hr_sharp_seq[:, ::-1, :, :]
            lr_sharp_seq = lr_sharp_seq[:, ::-1, :, :]
            flow = flow[:, ::-1, :, :]
            flow[:, :, :, 1] *= -1

        return lr_blur_seq, hr_sharp_seq, lr_sharp_seq, flow

    def np2tensor(self, x):
        # x shape: [T, H, W, C]

        # reshape to [C, T, H, W]
        ts = (3, 0, 1, 2)
        x = torch.Tensor(x.transpose(ts).astype(float)).mul_(1.0)
        # normalization [0,1]
        x = x / 255.0

        return x

    def flow2tensor(self, flow):
        # flow shape: [T, H, W, C]

        # reshape to [C, T, H, W]
        ts = (3, 0, 1, 2)
        flow = torch.Tensor(flow.transpose(ts).astype(float)).mul_(1.0)

        return flow

    def get_seq_path(self, bath_path):  # bath_path = /home/wyc/jasmine/dataset/dataset-bvsr/REDS4/train_blur_bicubic
        seq_list = []
        dir_list = glob.glob(os.path.join(bath_path, '*/*/*/*'))
        for dir in dir_list:   # dir = /home/wyc/jasmine/dataset/dataset-bvsr/REDS4/train_blur_bicubic/train/train_blur_bicubic/X4/001
            frame_list = sorted(glob.glob(os.path.join(dir, '*.png')))
            start = (self.num_seq - 1) // 2   # num_seq = 3
            end = len(frame_list) - (self.num_seq - 1) // 2
            for i in range(start, end):  # i = 中心帧的下标
                frame_seq = []
                for seq_num in range(self.num_seq):
                    frame_seq.append(frame_list[i + seq_num - start])
                seq_list.append(frame_seq)
        return seq_list

    def get_scene_token(self, lr_blur_path):
        center_frame_path = lr_blur_path[self.num_seq // 2]
        return os.path.basename(os.path.dirname(center_frame_path))

    def __len__(self):
        return self.num_data


class Custom_Dataset:
    def __init__(self, config):
        self.config = config
        self.num_seq = self.config.num_seq

        bath_path = os.path.join(config.custom_path)

        self.seq_path = self.get_seq_path(bath_path)
        self.num_data = len(self.seq_path)

        print(f'num custom dataset: {self.num_data}')

    def __getitem__(self, idx):
        # input
        lr_blur_path = self.seq_path[idx]
        lr_blur_seq = [cv2.imread(path) for path in lr_blur_path]
        lr_blur_seq = np.stack(lr_blur_seq, axis=0)

        filename = lr_blur_path[self.num_seq // 2]
        return self.np2tensor(lr_blur_seq), filename

    def np2tensor(self, x):
        # x shape: [T, H, W, C]

        # reshape to [C, T, H, W]
        ts = (3, 0, 1, 2)
        x = torch.Tensor(x.transpose(ts).astype(float)).mul_(1.0)
        # normalization [0,1]
        x = x / 255.0

        return x

    def get_seq_path(self, bath_path):
        seq_list = []
        frame_list = sorted(glob.glob(os.path.join(bath_path, '*.png')))
        start = (self.num_seq - 1) // 2
        end = len(frame_list) - (self.num_seq - 1) // 2
        for i in range(start, end):
            frame_seq = []
            for seq_num in range(self.num_seq):
                frame_seq.append(frame_list[i + seq_num - start])
            seq_list.append(frame_seq)
        return seq_list

    def __len__(self):
        return self.num_data
