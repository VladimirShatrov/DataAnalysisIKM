import requests
import pandas as pd
import time

def fetch_f1_multi_season(seasons=[2020, 2021, 2022, 2023, 2024, 2025]):
    all_results = []
    
    for season in seasons:
        print(f"\n--- Обработка сезона {season} ---")
        
        # 1. Получаем список гонок сезона
        calendar_url = f"http://api.jolpi.ca/ergast/f1/{season}.json"
        try:
            cal_res = requests.get(calendar_url)
            cal_res.raise_for_status()
            races = cal_res.json()['MRData']['RaceTable']['Races']
            
            if not races:
                print(f"Данные за {season} год пока недоступны или пусты.")
                continue

            # 2. Проходим по каждой гонке
            for race in races:
                round_num = race['round']
                race_name = race['raceName']
                
                # Запрос результатов конкретной гонки
                result_url = f"http://api.jolpi.ca/ergast/f1/{season}/{round_num}/results.json"
                res_resp = requests.get(result_url)
                
                if res_resp.status_code == 200:
                    data = res_resp.json()
                    race_data_list = data['MRData']['RaceTable']['Races']
                    
                    if race_data_list:
                        results = race_data_list[0]['Results']
                        print(f"Сезон {season}, Раунд {round_num}: {race_name} — загружено {len(results)} строк")
                        
                        for res in results:
                            all_results.append({
                                "season": season,                         # Числовой 1
                                "race_name": race_name,                   # Категориальный 1
                                "driver_name": f"{res['Driver']['givenName']} {res['Driver']['familyName']}", # Кат. 2
                                "constructor": res['Constructor']['name'],# Кат. 3
                                "status": res['status'],                  # Кат. 4
                                "grid": int(res['grid']),                # Числовой 2
                                "position": int(res['position']),        # Числовой 3
                                "points": float(res['points']),           # Числовой 4
                                "locality": race['Circuit']['Location']['locality'] # Кат. 5
                            })
                    
                # Пауза для стабильности API
                time.sleep(0.1)
                
        except Exception as e:
            print(f"Ошибка в сезоне {season}: {e}")

    # Создание финального DataFrame
    if all_results:
        df = pd.DataFrame(all_results)
        filename = "f1_data_2020_2025.csv"
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        
        print("\n" + "="*40)
        print(f"СБОР ЗАВЕРШЕН!")
        print(f"Итого строк: {len(df)}")
        print(f"Итого признаков: {len(df.columns)}")
        print(f"Файл сохранен как: {filename}")
        print("="*40)
    else:
        print("Данные не были собраны.")

if __name__ == "__main__":
    fetch_f1_multi_season()