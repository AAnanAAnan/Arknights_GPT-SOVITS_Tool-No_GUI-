import aiohttp
import os
import asyncio
import urllib.parse
import numpy as np
from fake_useragent import UserAgent
from lxml import etree
import cv2
import whisper
import langid
import sys

check_path = ['./AGST_data/','./AGST_data/output/','./AGST_data/output/audio/','./AGST_data/output/lyrics/','./AGST_data/output/ASR/']
language_code_list = {'中文':'ZH','日文':'JA','韩文':'KO','英文':'EN','法文':'FR','德文':'DE','俄文':'RU','意大利语':'IT'}
remove_list = ["繁体中文","繁体中文-方言"]
luo_xiaohei_remove_list = ["日语(猫形态)","中文-普通话(猫形态)"]
luo_xiaohei_url_check_list = ['部署1','部署2','作战中1','作战中2','作战中3','作战中4','选中干员1','选中干员2','戳一下','行动开始','信赖触摸']
print("欢迎使用Arknights_GPT-SOVITS_Tool,正在加载模型中......")
model = whisper.load_model("large-v3") 



async def get(session,url):
    async with session.get(url) as response:
        return await response.text()

def Check_path(path,operator_name,lan):
    operator_name2 = operator_name.split('(')[0]
    path_list = os.listdir(path)
    if operator_name in path_list:
        if not os.path.exists(f'{path}{operator_name}/{lan}'):
            os.mkdir(f'{path}{operator_name}/{lan}')
        return    
    if operator_name2 in path_list:
        os.rename(f'{path}{operator_name2}',f'{path}{operator_name}')
        if not os.path.exists(f'{path}{operator_name}/{lan}'):
            os.mkdir(f'{path}{operator_name}/{lan}')
        return    
    if operator_name and operator_name2 not in path_list:
        os.mkdir(f'{path}{operator_name}')
        os.mkdir(f'{path}{operator_name}/{lan}')

async def get_operator_voice_url(session,operator_name,operator_name2,lan,lan1,l):
    Check_path("./AGST_data/output/audio/",operator_name2,lan)
    response = await get(session,f'https://prts.wiki/w/{operator_name}/语音记录')
    html = etree.HTML(response, etree.HTMLParser())
    divs = html.xpath("//div[@class='voice-item-detail']")
    lyr_list = list(set([i.attrib['data-kind-name'] for i in divs]))
    if l not in lyr_list:
        return 
    divs = html.xpath("//div[@class='voice-data-item']")
    urls =[f"https://torappu.prts.wiki/assets/audio/{lan1}/{i.attrib['data-voice-filename'].lower()}?filename={operator_name}_{l}_{i.attrib['data-title']}.wav" for i in divs]
    if operator_name == "罗小黑":
        urls = [i.replace("voice_cn/char_4067_lolxh__1","voice_cn/char_4067_lolxh") if i.split('=')[1].split('_')[2].split('.')[0] in luo_xiaohei_url_check_list else i for i in urls]
    return urls

async def voice_download(session,operator_name2,url,lan):
    filename = urllib.parse.unquote(url.split("=")[1])
    save_path = f'./AGST_data/output/audio/{operator_name2}/{lan}/{filename}'
    if not os.path.exists(save_path) or os.path.getsize(save_path) == 0:
        async with session.get(url) as response:
                print(f"Downloading {filename}({url})")
                with open(save_path, 'wb') as f:
                    while True:
                        chunk = await response.content.read(1024)
                        if not chunk:
                            break
                        f.write(chunk)

async def download_voice(session,operator_name,operator_name2,lan,lan1,l):
    urls = await get_operator_voice_url(session,operator_name,operator_name2,lan,lan1,l)
    if urls is None:
        return
    await asyncio.sleep(0.05)
    download_tasks = [voice_download(session,operator_name2,i,lan) for i in urls]
    await asyncio.gather(*download_tasks)

def check_operator():
    name = input("请输入干员名字：")
    if name == "泰拉大陆调查团" or name == "Miss.Christine":
        print("你不会想训练猫的模型吧？")
        check_operator()
    else:
        return name

async def check_promotion(session,operator_name):
    response = await get(session,f'https://prts.wiki/w/{operator_name}')
    html = etree.HTML(response, etree.HTMLParser())
    spans = html.xpath("//span[@class='nodesktop']")
    res = [i.xpath('span//a[@title]') for i in spans]
    res = [i.attrib['title'] for q in res for i in q]
    res.append(operator_name)
    return res


async def get_selectable_languages(session,operator_name):
    response = await get(session,f'https://prts.wiki/w/{operator_name}/语音记录')
    html = etree.HTML(response,etree.HTMLParser())
    div = html.xpath("//div[@id='voice-data-root']")[0]
    div = div.attrib['data-voice-base']
    lans = div.split(',')
    audio_lans = {i.split(':')[0]:i.split(':')[1] for i in lans}
    audio_lans = replace_dict_key(audio_lans,"中文-普通话","中文")
    divs = html.xpath("//div[@class='voice-item-detail']")
    lans = [i.attrib['data-kind-name'] for i in divs]
    lyr_lans = list(set(lans))
    [lyr_lans.remove(i) for i in lyr_lans if i.split('(')[0] == "繁体中文" or i.split('-')[0]  == "繁体中文"]
    check_lans_list = [i[0] for i in lyr_lans]
    [lyr_lans.remove(i) for i in lyr_lans if i[0] not in check_lans_list]
    lyr_lans.sort()
    if operator_name == "罗小黑":
        {audio_lans.pop(i) for i in luo_xiaohei_remove_list}
    audio_lan = sorted(audio_lans)
    audio_lans = {i : audio_lans.get(i) for i in audio_lan}
    lyr_audio_lans = {operator_name:dict(zip(lyr_lans,audio_lans.values()))}
    print(lyr_audio_lans)
    return lyr_audio_lans

def replace_dict_key(dict_obj,old_key,new_key):
    new_dict = {}
    for key,value in dict_obj.items():
        if key == old_key:
            new_dict[new_key] = value
        else:
            new_dict[key] = value
    return new_dict

def GSV_ASR(audio_path,lyr_path,operator_name,lan):
    read_files = os.listdir(lyr_path)
    read_files_num = range(len(read_files))
    read_files = dict(zip(read_files_num,read_files))
    lyrs = {}
    operator_names = [] 
    for k,v in read_files.items():
        r = os.path.splitext(v)
        operator_names.append(r[0].split('_')[0])
        if r[1] == '.npy':
            operator_lyr = np.load(f'{lyr_path}/{v}',allow_pickle=True).item()
            lyrs.update(operator_lyr)
    lyrs_1 = sorted(lyrs)
    lyrs_2 = [lyrs.get(i) for i in lyrs_1]
    lyr_lan = language_code_list.get(lan)
    for operator_name in operator_names:
        audio = os.listdir(audio_path)
        voice_path = [os.path.abspath(f"{audio_path}/{i}") for i in audio]
    voice_path = sorted(voice_path)
    lyrs = dict(zip(voice_path,lyrs_2))
    asr = [f"{k}|{operator_name}_{lan}|{lyr_lan}|{v}" for k , v in lyrs.items()]
    with open(f'./AGST_data/output/ASR/{operator_name}_{lan}.list','w',encoding='utf-8') as f:
        f.write('\n'.join(asr))

async def get_operator_lyrics(session,operator_name,operator_name2,lan,l):
    Check_path("./AGST_data/output/lyrics/",operator_name2,lan)
    lan2 = language_code_list.get(lan)
    url = f'https://prts.wiki/w/{operator_name}/语音记录'
    response = await get(session,url)
    html = etree.HTML(response, etree.HTMLParser())
    divs = html.xpath("//div[@class='voice-item-detail']")
    lyr_list = list(set([i.attrib['data-kind-name'] for i in divs]))
    if l not in lyr_list:
        return 
    divs = html.xpath(f"//div[@data-kind-name='{l}']")
    lyrics = [i.text for i in divs]
    divs = html.xpath(f"//div[@class='voice-data-item']")
    lyrics_2 = [f"{operator_name}_{l}_{i.attrib['data-title']}" for i in divs]
    lyr = dict(zip(lyrics_2,lyrics))
    lyr2 = {r : model.transcribe(f'./AGST_data/output/audio/{operator_name2}/{lan}/{r}.wav',language = lan2.lower())['text'] for r in lyrics_2 if langid.classify(str(lyr.get(r)))[0] != lan2.lower()}
    change = [f"已将{k}文本更改为{v}" for k,v in lyr2.items()]
    for i in change:
        print(i)
    lyr.update(lyr2)
    np.save(f'./AGST_data/output/lyrics/{operator_name2}/{lan}/{operator_name}_{l}.npy',lyr)
    with open(f'./AGST_data/output/lyrics/{operator_name2}/{lan}/{operator_name}_{l}.txt','w',encoding='utf-8') as f:
        for k , v in lyr.items():
            f.write(f"\n{k}:{v}")

async def main():
    print("模型加载完成！请按1继续")
    while True:
        if input() == "1":
            if not os.path.exists('./resources/img/Cat.png'):
                print("敢删我的猫！不给你用了！")
                sys.exit()
            headers= {'User-Agent':str(UserAgent().random)}
            async with aiohttp.ClientSession(headers=headers) as session:
                [os.mkdir(i) for i in check_path if not os.path.exists(i)]
                operator_name = check_operator()
                operator_name_list = await check_promotion(session,operator_name)
                tasks = [get_selectable_languages(session,i) for i in operator_name_list]
                res = await asyncio.gather(*tasks)
                print("可下载干员数为：" + str(len(operator_name_list)))
                reply = [f"{k}有{list(v.keys())}可下载"for i in res for k, v in i.items()]
                print('\n'.join(reply))
                lan = input("请输入下载语音的语言，只可输一种(注：若输入原形态有而异格形态没有的语种，则只会整理原形态的标注文件)：")
                operator_name_list2 = [i.split('(')[0] for i in operator_name_list]
                operator_name2 = f"{min(operator_name_list2,key = len)}"
                if len(operator_name_list2) > 1:
                    operator_name2 += "(含异格)"
                lans = [l for i in res for v in i.values() for l in v.keys() if l.split('(')[0] == lan ] 
                [res.remove(i) for i in res for v in i.values() if lan not in list(v.keys())]
                tasks = [download_voice(session,k,operator_name2,lan,v.get(l),l) for i in res for k,v in i.items() for l in lans]
                await asyncio.gather(*tasks)
                print("语音下载完成！")
                tasks2 = [get_operator_lyrics(session,k,operator_name2,lan,l) for i in res for k,v in i.items() for l in lans]
                await asyncio.gather(*tasks2)
                print("台词下载完成！")
                GSV_ASR(f'./AGST_data/output/audio/{operator_name2}/{lan}',f'./AGST_data/output/lyrics/{operator_name2}/{lan}',operator_name2,lan)
                print(f"{operator_name}干员资料已整理完成，如需继续请按1，否则按任意键退出。")
        else:
            sys.exit()
            

if __name__ == '__main__':
    loop = asyncio.get_event_loop()
    loop.run_until_complete(main())
