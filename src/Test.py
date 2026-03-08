from torchvision.transforms.functional import to_pil_image
from model.ENet import ENet
from torchvision import io
import torch
import time

CLASS_MAP = {
    'sky': 0x0000ff,
    'foliage': 0x00ff00,
    'interface': 0x00ff88,
    'object': 0x00ffff,
    'transport': 0x8800ff,
    'entity': 0xff0000,
    'building': 0xff00ff,
    'road': 0xffff00,
    'water': 0xffffff
}

CLASSES = 8
IMAGES = 9

class sosi:
    def __init__(self) -> None:
        self.hoba = 0

def main():
    model = ENet(CLASSES)
    model = model.cuda()
    model.load_state_dict(torch.load('aaad.h5'))
    model.eval()
    for i in range(IMAGES):
        print(f'{i + 1}/{IMAGES}', end='\r')
        with torch.no_grad():
            a = model((io.read_image(f'temp/{i}.png', mode=io.ImageReadMode.RGB).cuda().to(dtype=torch.float32) / 256).unsqueeze(0))
        
        a = torch.argmax(torch.permute(a[0], (1, 2, 0)), dim=2)
        #out = torch.zeros((360, 640, 3), dtype=torch.uint8)
        #out[a == 1] = torch.asarray([255, 255, 0])
        #out[a == 2] = torch.asarray([255, 0, 255])
        #out[a == 3] = torch.asarray([0, 255, 255])
        #out[a == 4] = torch.asarray([0, 255, 0])
        #out[a == 5] = torch.asarray([127, 0, 255])
        #out[a == 6] = torch.asarray([255, 0, 0])
        #out[a == 7] = torch.asarray([0, 255, 127])
        #out = torch.permute(out, (2, 0, 1))

        out_r = torch.zeros((360, 640), dtype=torch.uint8).cuda()
        out_g = torch.zeros((360, 640), dtype=torch.uint8).cuda()
        out_b = torch.zeros((360, 640), dtype=torch.uint8).cuda()

        out_r[a == 1] = 255
        out_g[a == 1] = 255
        out_b[a == 1] = 0

        out_r[a == 2] = 255
        out_g[a == 2] = 0
        out_b[a == 2] = 255

        out_r[a == 3] = 0
        out_g[a == 3] = 255
        out_b[a == 3] = 255

        out_r[a == 4] = 0
        out_g[a == 4] = 255
        out_b[a == 4] = 0

        out_r[a == 5] = 127
        out_g[a == 5] = 0
        out_b[a == 5] = 255

        out_r[a == 6] = 255
        out_g[a == 6] = 0
        out_b[a == 6] = 0

        out_r[a == 7] = 0
        out_g[a == 7] = 255
        out_b[a == 7] = 127

        out_r = out_r.unsqueeze(0)
        out_g = out_g.unsqueeze(0)
        out_b = out_b.unsqueeze(0)

        out = torch.cat((out_r, out_g, out_b)).cpu()

        io.write_png(out, f'temp/{i}_map.png', compression_level=0)
    
    return
    print(1)

    a = io.read_image(f'bbb.png', mode=io.ImageReadMode.RGB)
    print(a)

    return
    a = (torch.rand((1, 640, 640)) * 5).byte()
    a[a == 0] = 10
    a[a == 3] = 51
    print(a.unique())

    return
    a = (torch.rand((1, 640, 640)) * 0xff).byte()
    b = io.read_image(f'dataset/v2/bld/0.png', mode=io.ImageReadMode.RGB)
    
    to_pil_image(torch.cat((b, a)), mode='RGBA').save('sosiii.png', quality=100, subsampling=0)

if __name__ == '__main__':
    main()

