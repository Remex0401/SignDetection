import argparse
import shutil
import sys
from datetime import datetime
from math import isfinite
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from dane import STARE_DANE, WZORCE, identyfikator_filmu, przygotuj, stare_klatki
from klatki import ROOT, etykieta, oznacz, probki


EKSPERYMENTY = ROOT / "eksperymenty"
MODELE = ("realne", "czyste")
EPOKI = 12


def trenuj(stare_dane=STARE_DANE, wzorce=WZORCE, zrodlo=None, device=None, road_markings=False):
    wagi_startowe = ROOT / "yolo26n.pt"
    if not wagi_startowe.is_file():
        raise ValueError(f"Brak wspólnych wag startowych: {wagi_startowe}")
    if zrodlo is not None and not (zrodlo / "realne" / "weights" / "best.pt").is_file():
        raise ValueError(f"Brak wag realne w eksperymencie: {zrodlo}")
    folder = EKSPERYMENTY / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    konfiguracje = przygotuj(folder, stare_dane, wzorce, road_markings)
    if zrodlo is not None:
        # Porównujemy te same listy klatek, niezależnie od przeniesienia repozytorium.
        def klatki(plik):
            return sorted(w.replace("\\", "/").casefold().rsplit("/images/", 1)[-1]
                          for w in plik.read_text(encoding="utf-8").splitlines() if w.strip())
        for nazwa in ("train_realne.txt", "val.txt", "test.txt"):
            if klatki(zrodlo / nazwa) != klatki(folder / nazwa):
                raise ValueError(f"Zmieniony podział danych względem {zrodlo.name}: {nazwa}")
        cel = folder / "realne" / "weights"
        cel.mkdir(parents=True)
        shutil.copy2(zrodlo / "realne" / "weights" / "best.pt", cel / "best.pt")
        (folder / "pochodzenie.txt").write_text(
            f"realne: niezmienione best.pt z {zrodlo.name}\n"
            f"czyste: nowy trening od yolo26n.pt, syntetyczna jezdnia jako tło: {road_markings}\n",
            encoding="utf-8")
        (folder / "niepromowany.txt").write_text(
            "Eksperyment porównawczy; wybierz go jawnie przez --experiment.\n", encoding="utf-8")
    for model, yaml in zip(MODELE, konfiguracje):
        if zrodlo is not None and model == "realne":
            continue
        print(f"Trenuję model: {model}", flush=True)
        # Oba modele zaczynają z tych samych wag.
        YOLO(str(wagi_startowe)).train(
            data=str(yaml), epochs=EPOKI, imgsz=640, batch=8, workers=0,
            project=str(folder), name=model, plots=False, device=device,
        )
    return folder


def ostatni_eksperyment():
    for folder in sorted(EKSPERYMENTY.glob("*"), reverse=True):
        if (folder / "niepromowany.txt").is_file():
            continue
        if (folder / "porownanie.txt").is_file() and all(
            (folder / nazwa / "weights" / "best.pt").is_file() for nazwa in MODELE
        ):
            return folder
    raise ValueError(f"Brak kompletnego eksperymentu w {EKSPERYMENTY} "
                     "(porownanie.txt oraz realne/weights/best.pt i czyste/weights/best.pt).")


def porownaj(folder, device=None):
    wyniki = ["Test na tych samych klatkach z odłożonego filmu."]
    for nazwa in MODELE:
        wagi = folder / nazwa / "weights" / "best.pt"
        # YAML realne.yaml wskazuje wspólny zbiór testowy obu modeli.
        metryki = YOLO(str(wagi)).val(
            data=str(folder / "realne.yaml"), split="test", imgsz=640,
            batch=8, workers=0, plots=False, project=str(folder), name=f"test_{nazwa}", device=device,
        )
        wyniki.append(f"{nazwa}: mAP50 = {metryki.box.map50:.3f}, mAP50-95 = {metryki.box.map:.3f}")
    raport = folder / "porownanie.txt"
    raport.write_text("\n".join(wyniki) + "\n", encoding="utf-8")
    print("\n".join(wyniki))
    print(f"Raport: {raport}")


def analizuj(film, folder, nazwy, device=None):
    film = film.expanduser().resolve()
    if not film.is_file():
        raise ValueError(f"Nie znaleziono filmu: {film}")
    wagi = [(nazwa, folder / nazwa / "weights" / "best.pt") for nazwa in nazwy]
    for _, plik in wagi:
        if not plik.is_file():
            raise ValueError(f"Brak wag modelu: {plik}")
    modele = [(nazwa, YOLO(str(plik))) for nazwa, plik in wagi]
    wynik = ROOT / "wyniki" / f"{film.stem}_{'_'.join(nazwy)}_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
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
                if szer < 2 or wys < 2:
                    raise ValueError(f"Nieprawidłowy rozmiar klatki: {w}x{h}")
                try:
                    wynik.parent.mkdir(exist_ok=True)
                    zapis = cv2.VideoWriter(str(wynik), cv2.VideoWriter_fourcc(*"mp4v"),
                                            fps, (szer * len(modele), wys))
                except (OSError, cv2.error) as blad:
                    raise ValueError(f"Nie można zapisać MP4: {wynik} ({blad})") from blad
                if not zapis.isOpened():
                    raise ValueError(f"Nie można zapisać MP4: {wynik}")
            podglady = []
            for nazwa, detektor in modele:
                wykrycia = detektor.predict(obraz, imgsz=640, conf=0.25, verbose=False, device=device)[0]
                podglad = wykrycia.plot(labels=False)
                if podglad.shape[:2] != (wys, szer):
                    podglad = cv2.resize(podglad, (szer, wys))
                cv2.rectangle(podglad, (8, 8), (170, 44), (0, 0, 0), -1)
                cv2.putText(podglad, nazwa.upper(), (16, 34), cv2.FONT_HERSHEY_SIMPLEX,
                            .85, (255, 255, 255), 2)
                podglady.append(podglad)
                try:
                    zapis.write(np.hstack(podglady) if len(podglady) == 2 else podglady[0])
                except cv2.error as blad:
                    raise ValueError(f"Nie można zapisać MP4: {wynik} ({blad})") from blad
            zapisane += 1
            if zapisane % 250 == 0:
                print(f"Przetworzono {zapisane} klatek...", flush=True)
    finally:
        kamera.release()
        if zapis is not None:
            zapis.release()
    if not zapisane:
        raise ValueError("Film nie zawiera klatek do analizy.")
    # VideoWriter nie zwraca statusu zapisu pojedynczej klatki.
    kontrola = cv2.VideoCapture(str(wynik))
    try:
        ok, _ = kontrola.read()
        if not ok or kontrola.get(cv2.CAP_PROP_FRAME_COUNT) != zapisane:
            raise ValueError(f"Nie można odczytać kompletnego MP4: {wynik}")
    finally:
        kontrola.release()
    print(f"Film: {wynik} ({zapisane} klatek, {fps:g} FPS)")
    return wynik


def wybierz_film():
    filmy = [
        plik
        for folder in (ROOT.parent / "filmy", ROOT.parent / "filmy_nowe")
        if folder.is_dir()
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


def wybierz_eksperyment(eksperyment=None):
    if eksperyment is None:
        return ostatni_eksperyment()
    folder = Path(eksperyment).expanduser()
    if not folder.is_absolute() and folder.parent == Path(".") and not folder.is_dir():
        folder = EKSPERYMENTY / folder
    return folder.resolve()


def menu(args):
    while True:
        try:
            film = wybierz_film()
            if film is None:
                break
            print(f"\nFilm: {film.name}\n1. Trenuj\n2. Analizuj\n0. Wybierz inny film")
            wybor = input("Wybierz numer: ").strip()
            if wybor == "1":
                test = {identyfikator_filmu(plik, stary=True)
                        for plik in stare_klatki("test", args.dataset)}
                if film.stem.casefold() in test:
                    raise ValueError("Ten film służy do testu. Wybierz inny do treningu.")
                folder = probki(film, "train")
                if oznacz(folder):
                    if any(etykieta(p).is_file() for p in folder.glob("*.jpg")):
                        porownaj(trenuj(args.dataset, args.patterns))
                    else:
                        print("Najpierw zapisz przynajmniej jedną klatkę.")
            elif wybor == "2":
                nazwa = input("Model (Enter = oba, 1 = realne, 2 = czyste): ").strip()
                if nazwa not in ("", "1", "2"):
                    raise ValueError("Wybierz 1, 2 albo Enter.")
                modele = MODELE if not nazwa else (MODELE[int(nazwa) - 1],)
                analizuj(film, wybierz_eksperyment(args.experiment), modele, args.device)
            elif wybor != "0":
                print("Wybierz 1 albo 2.")
        except (OSError, ValueError, cv2.error) as blad:
            print(blad)


def main():
    parser = argparse.ArgumentParser(description="Detekcja znaków drogowych na filmie (bez argumentów: menu).")
    tryby = parser.add_mutually_exclusive_group()
    tryby.add_argument("--video", type=Path, help="Ścieżka do filmu do analizy")
    tryby.add_argument("--retrain-clean", action="store_true", help="Trenuj od nowa tylko czyste z zachowaniem wag realne")
    parser.add_argument("--road-markings", action="store_true", help="Eksperymentalne syntetyczne oznakowanie jezdni jako tło")
    parser.add_argument("--models", choices=("both", *MODELE), default="both", help="Wybór modeli (domyślnie: both)")
    parser.add_argument("--device", help="Urządzenie do analizy/treningu CLI, np. cpu lub 0 (GPU); domyślnie automatyczne")
    parser.add_argument("--experiment", help="ID eksperymentu lub ścieżka do jego katalogu")
    parser.add_argument("--dataset", type=Path, default=STARE_DANE, help="Katalog dataset_v2 do treningu/testu")
    parser.add_argument("--patterns", type=Path, default=WZORCE, help="Katalog grafik wzorcowych do treningu")
    args = parser.parse_args()
    if args.road_markings and not args.retrain_clean:
        parser.error("--road-markings wymaga --retrain-clean")
    if args.retrain_clean:
        folder = trenuj(args.dataset, args.patterns,
                        wybierz_eksperyment(args.experiment), args.device, args.road_markings)
        porownaj(folder, args.device)
    elif args.video is None:
        args.dataset = args.dataset.expanduser().resolve()
        args.patterns = args.patterns.expanduser().resolve()
        menu(args)
    else:
        if not args.video.expanduser().is_file():
            raise ValueError(f"Nie znaleziono filmu: {args.video.expanduser()}")
        nazwy = MODELE if args.models == "both" else (args.models,)
        analizuj(args.video, wybierz_eksperyment(args.experiment), nazwy, args.device)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nKoniec.")
    except (OSError, ValueError, RuntimeError, cv2.error) as blad:
        print(f"Błąd: {blad}", file=sys.stderr)
        sys.exit(1)
