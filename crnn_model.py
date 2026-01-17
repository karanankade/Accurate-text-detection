import torch
import torch.nn as nn
import torch.nn.functional as F


class BidirectionalLSTM(nn.Module):
    def __init__(self, nIn, nHidden, nOut):
        super().__init__()
        self.rnn = nn.LSTM(nIn, nHidden, bidirectional=True, batch_first=True)
        self.linear = nn.Linear(nHidden * 2, nOut)
    def forward(self, x):
        x, _ = self.rnn(x)
        T, B, H = x.size(1), x.size(0), x.size(2)
        x = x.contiguous().view(T * B, H)
        x = self.linear(x)
        x = x.view(B, T, -1)
        return x


class CRNN(nn.Module):
    def __init__(self, imgH, num_classes, input_nc=1):
        super().__init__()
        ks = [3, 3, 3, 3, 3, 3, 2]
        ps = [1, 1, 1, 1, 1, 1, 0]
        ss = [1, 1, 1, 1, 1, 1, 1]
        nm = [64, 128, 256, 256, 512, 512, 512]
        cnn = nn.Sequential()
        def conv_relu(i, o, k, s, p):
            cnn.append(nn.Conv2d(i, o, k, s, p))
            cnn.append(nn.BatchNorm2d(o))
            cnn.append(nn.ReLU(True))
        conv_relu(input_nc, nm[0], ks[0], ss[0], ps[0])
        cnn.append(nn.MaxPool2d(2, 2))
        conv_relu(nm[0], nm[1], ks[1], ss[1], ps[1])
        cnn.append(nn.MaxPool2d(2, 2))
        conv_relu(nm[1], nm[2], ks[2], ss[2], ps[2])
        conv_relu(nm[2], nm[3], ks[3], ss[3], ps[3])
        cnn.append(nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
        conv_relu(nm[3], nm[4], ks[4], ss[4], ps[4])
        cnn.append(nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
        conv_relu(nm[4], nm[5], ks[5], ss[5], ps[5])
        cnn.append(nn.Conv2d(nm[5], nm[6], ks[6], ss[6], ps[6]))
        cnn.append(nn.BatchNorm2d(nm[6]))
        cnn.append(nn.ReLU(True))
        self.cnn = cnn
        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, 256, 256),
            BidirectionalLSTM(256, 256, num_classes),
        )
        self.imgH = imgH
    def forward(self, x):
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        assert h == 1
        conv = conv.squeeze(2)
        conv = conv.permute(0, 2, 1)
        out = self.rnn(conv)
        return out


class Tokenizer:
    def __init__(self, charset: str):
        self.chars = charset
        self.blank = 0
        self.c2i = {c: i + 1 for i, c in enumerate(self.chars)}
        self.i2c = {i + 1: c for i, c in enumerate(self.chars)}
        self.i2c[self.blank] = ""
    def decode(self, logits):
        probs = F.log_softmax(logits, dim=-1)
        seq = probs.argmax(-1).squeeze(0).tolist()
        out = []
        prev = None
        for idx in seq:
            if idx != prev and idx != self.blank:
                out.append(self.i2c.get(idx, ""))
            prev = idx
        return "".join(out)


def create_crnn(num_classes: int, imgH: int = 32):
    return CRNN(imgH=imgH, num_classes=num_classes, input_nc=1)


def preprocess_bgr(img_bgr, imgH=32, imgW=160):
    import cv2
    import numpy as np
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (imgW, imgH), interpolation=cv2.INTER_AREA)
    norm = resized.astype("float32") / 255.0
    ts = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0)
    return ts


def crnn_infer_bgr(img_bgr, weights_path: str, charset: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer(charset)
    model = create_crnn(num_classes=len(charset) + 1, imgH=32)
    model.to(device)
    try:
        sd = torch.load(weights_path, map_location=device)
        model.load_state_dict(sd)
    except Exception:
        return None
    model.eval()
    x = preprocess_bgr(img_bgr, imgH=32, imgW=160).to(device)
    with torch.no_grad():
        logits = model(x)
    text = tok.decode(logits.cpu())
    return text
