import sys, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
df = pd.read_csv('steam_final_analysis_paid_only.csv', low_memory=False)

print('=== dlc_available (DLC 수) ===')
print(df['dlc_available'].describe().to_string())

print('\n=== content_descriptor null 비율 ===')
n = df['content_descriptor'].isnull().sum()
print(f'null={n} ({n/len(df)*100:.1f}%)')

print('\n=== about_description 길이 분포 ===')
lens = df['about_description'].fillna('').str.len()
print(lens.describe().to_string())

print('\n=== title 길이 분포 ===')
print(df['title'].str.len().describe().to_string())

print('\n=== genres 카운트 (장르 수) ===')
gcnt = df['genres'].fillna('').apply(lambda x: len([g for g in x.split(', ') if g]))
print(gcnt.describe().to_string())

print('\n=== categories 카운트 (카테고리 수) ===')
ccnt = df['categories'].fillna('').apply(lambda x: len([c for c in x.split(', ') if c]))
print(ccnt.describe().to_string())

print('\n=== developer/publisher 게임 수 ===')
dev_cnt = df['developer'].value_counts()
pub_cnt = df['publisher'].value_counts()
print('developer: 평균', round(df['developer'].map(dev_cnt).mean(), 2),
      '/ 중앙값', df['developer'].map(dev_cnt).median())
print('publisher: 평균', round(df['publisher'].map(pub_cnt).mean(), 2),
      '/ 중앙값', df['publisher'].map(pub_cnt).median())
