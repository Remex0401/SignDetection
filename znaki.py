from datetime import datetime
from math import isfinite
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from dane import przygotuj, stare_klatki
from klatki import ROOT, etykieta, oznacz, probki


EKSPERYMENTY = ROOT / "eksperymenty"
MODELE = ("realne", "czyste")
EPOKI = 12


def trenuj():
    folder = EKSPERYMENTY / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    konfiguracje = przygotuj(folder)
    for model, yaml in zip(MODELE, konfiguracje):
        print(f"Trenuję model: {model}", flush=True)
        # Oba modele zaczynają z tych samych wag.
        YOLO(str(ROOT / "yolo26n.pt")).train(
            data=str(yaml), epochs=EPOKI, imgsz=640, batch=8, workers=0,
            project=str(folder), name=model, plots=False,
        )
    return folder


def ostatni_eksperyment():
    for folder in sorted(EKSPERYMENTY.glob("*"), reverse=True):
        if (folder / "porownanie.txt").is_file() and all(
            (folder / nazwa / "weights" / "best.pt").is_file() for nazwa in MODELE
        ):
            return folder
    raise ValueError("Najpierw ukończ trening obu modeli w opcji 1.")


def porownaj(folder):
    wyniki = ["Test na tych samych klatkach z odłożonego filmu."]
    for nazwa in MODELE:
        wagi = folder / nazwa / "weights" / "best.pt"
        # YAML realne.yaml wskazuje wspólny zbiór testowy obu modeli.
        metryki = YOLO(str(wagi)).val(
            data=str(folder / "realne.yaml"), split="test", imgsz=640,
            batch=8, workers=0, plots=False, project=str(folder), name=f"test_{nazwa}",
        )
        wyniki.append(f"{nazwa}: mAP50 = {metryki.box.map50:.3f}, mAP50-95 = {metryki.box.map:.3f}")
    raport = folder / "porownanie.txt"
    raport.write_text("\n".join(wyniki) + "\n", encoding="utf-8")
    print("\n".join(wyniki))
    print(f"Raport: {raport}")


def analizuj(film, folder, nazwy):
    modele = [(nazwa, YOLO(str(folder / nazwa / "weights" / "best.pt"))) for nazwa in nazwy]
    wynik = ROOT / "wyniki" / f"{film.stem}_{'_'.join(nazwy)}_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    kamera = cv2.VideoCapture(str(film))
    zapis = None
    zapisane = 0
    try:
        fps = kamera.get(cv2.CAP_PROP_FPS)
        if not kamera.isOpened() or not isfinite(fps) or fps <= 0:
            raise ValueError(f"Nie można odczytać filmu: {film}")
        while True:
            ok, obraz = kamera.read()
            if not ok:
                break
            if zapis is None:
                h, w = obraz.shape[:2]
                skala = min(1, 1920 / w) if len(modele) == 2 else 1
                szer, wys = round(w * skala), round(h * skala)
                szer, wys = szer - szer % 2, wys - wys % 2
                wynik.parent.mkdir(exist_ok=True)
                zapis = cv2.VideoWriter(str(wynik), cv2.VideoWriter_fourcc(*"mp4v"),
                                        fps, (szer * len(modele), wys))
                if not zapis.isOpened():
                    raise ValueError(f"Nie można zapisać MP4: {wynik}")
            podglady = []
            for nazwa, detektor in modele:
                wykrycia = detektor.predict(obraz, imgsz=640, conf=0.25, verbose=False)[0]
                podglad = wykrycia.plot(labels=False)
                if podglad.shape[:2] != (wys, szer):
                    podglad = cv2.resize(podglad, (szer, wys))
                cv2.rectangle(podglad, (8, 8), (170, 44), (0, 0, 0), -1)
                cv2.putText(podglad, nazwa.upper(), (16, 34), cv2.FONT_HERSHEY_SIMPLEX,
                            .85, (255, 255, 255), 2)
                podglady.append(podglad)
            zapis.write(np.hstack(podglady) if len(podglady) == 2 else podglady[0])
            zapisane += 1
            if zapisane % 250 == 0:
                print(f"Przetworzono {zapisane} klatek...", flush=True)
    finally:
        kamera.release()
        if zapis is not None:
            zapis.release()
    if not zapisane:
        raise ValueError("Film nie zawiera klatek do analizy.")
    print(f"Film: {wynik} ({zapisane} klatek, {fps:g} FPS)")
    return wynik


def wybierz_film():
    filmy = [
        plik
        for folder in (ROOT.parent / "filmy", ROOT.parent / "filmy_nowe")
        for plik in sorted(folder.glob("*"))
        if plik.is_file() and plik.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
    ]
    for numer, film in enumerate(filmy, 1):
        print(f"{numer}. {film.name}")
    odpowiedz = input("Numer filmu lub ścieżka (0 = wyjście): ").strip().strip('"')
    if odpowiedz in ("0", ""):
        return None
    if odpowiedz.isdecimal() and 1 <= int(odpowiedz) <= len(filmy):
        return filmy[int(odpowiedz) - 1]
    film = Path(odpowiedz)
    if not film.is_file():
        raise ValueError(f"Nie znaleziono filmu: {film}")
    return film


def main():
    while True:
        film = wybierz_film()
        if film is None:
            break
        print(f"\nFilm: {film.name}\n1. Trenuj\n2. Analizuj\n0. Wybierz inny film")
        wybor = input("Wybierz numer: ").strip()
        try:
            if wybor == "1":
                test = {plik.stem.rsplit("_", 1)[0].casefold() for plik in stare_klatki("test")}
                if film.stem.casefold() in test:
                    raise ValueError("Ten film służy do testu. Wybierz inny do treningu.")
                folder = probki(film, "train")
                if oznacz(folder):
                    if any(etykieta(p).is_file() for p in folder.glob("*.jpg")):
                        porownaj(trenuj())
                    else:
                        print("Najpierw zapisz przynajmniej jedną klatkę.")
            elif wybor == "2":
                nazwa = input("Model (Enter = oba, 1 = realne, 2 = czyste): ").strip()
                if nazwa not in ("", "1", "2"):
                    raise ValueError("Wybierz 1, 2 albo Enter.")
                modele = MODELE if not nazwa else (MODELE[int(nazwa) - 1],)
                analizuj(film, ostatni_eksperyment(), modele)
            elif wybor != "0":
                print("Wybierz 1 albo 2.")
        except (OSError, ValueError, cv2.error) as blad:
            print(blad)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nKoniec.")
    except (OSError, ValueError) as blad:
        print(blad)
