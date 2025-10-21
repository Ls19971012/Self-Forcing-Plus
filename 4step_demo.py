from pipeline.bidirectional_inference import BidirectionalInferenceT2IPipeline
import torch


@torch.inference_mode()
def main():

    device = torch.device('cuda:0')
    pipe = BidirectionalInferenceT2IPipeline(
        device=device,
        model_name='Qwen-Image',
        pretrain_weight='./out_1200.safetensors'
    )
    
    width, height = (928, 928)

    noise = torch.randn((1, 16, 1, width // 8, height // 8), dtype=torch.bfloat16, device=device)

    prompts = ['三位年轻女孩站在一条狭窄的小巷中，身穿统一的校服，神情紧张而专注。她们手中各自拿着一个卡通面具，面具造型生动有趣，增添了一丝俏皮氛围。周围空气中飘散着五颜六色的纸屑，仿佛刚刚经历了一场欢快的庆祝活动，纸屑随风缓缓落下，营造出动态却不失宁静的画面感。  女孩们站成一字排开，彼此之间略有间隔，姿态各异却都显得小心翼翼，似乎在躲避什么，又或是在准备某个秘密行动。背景是一面深紫色的墙壁，色彩浓郁而沉静，与明亮的纸屑形成鲜明对比，增强了画面的层次感。整体构图紧凑而富有张力，光线柔和，呈现出一种青春洋溢又略带神秘的氛围。  画面风格为写实摄影风，细节丰富，色彩还原自然，突出人物情绪与环境氛围的融合。超清，4K，电影级构图']
    img = pipe.inference(noise=noise, text_prompts=prompts)
    img[0].save('output.png')



if __name__ == '__main__':
    main()