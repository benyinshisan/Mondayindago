"""Prepare installed Microsoft YaHei font faces for local PDF rendering.

Font files remain local and are not copied into Git. Requires fontTools.
Author: 陈博文 2260031814.
"""
import argparse
from pathlib import Path
from fontTools.ttLib import TTFont

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 a.out.mkdir(parents=True,exist_ok=True)
 for source,dest in [('msyh.ttc','regular.ttf'),('msyhbd.ttc','bold.ttf')]:
  font=TTFont(a.source/source,fontNumber=0);font.save(a.out/dest);font.close()
 print('Two local font faces prepared.')

if __name__=='__main__':main()
