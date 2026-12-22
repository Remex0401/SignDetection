import json
import re

import cv2
import numpy as np

from klatki import ROOT, DANE, etykieta, odczytaj, zapisz


STARE_DANE = ROOT / "dataset_v2"
WZORCE = ROOT / "wzorce"


def stare_klatki(zbior, stare_dane=STARE_DANE):
    return [plik for plik in sorted((stare_dane / "images" / zbior).glob("*.jpg"))
            if etykieta(plik, stare_dane).is_file()]


def identyfikator_filmu(plik, stary=False):
    return (plik.stem.rsplit("_", 1)[0] if stary else plik.parent.name).casefold()


def nowe_klatki(zbior):
    return [plik for plik in sorted((DANE / "images" / zbior).glob("*/*.jpg"))
            if etykieta(plik, DANE).is_file()]


def konfiguracja(folder, nazwa, train, val, test):
    for zbior, klatki in ((f"train_{nazwa}", train), ("val", val), ("test", test)):
        (folder / f"{zbior}.txt").write_text(
            "\n".join(plik.as_posix() for plik in klatki) + "\n", encoding="utf-8"
        )
    yaml = folder / f"{nazwa}.yaml"
    yaml.write_text(
        f"path: {json.dumps(folder.as_posix(), ensure_ascii=False)}\n"
        f"train: train_{nazwa}.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: znak\n",
        encoding="utf-8",
    )
    return yaml


def wczytaj_wzorce(wzorce=WZORCE):
    grafiki = []
    kod = r"^[ABCD]-\d+[a-z]?(?:[-_ ]|$)"
    for plik in sorted(wzorce.rglob("*")):
        if plik.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        # Oznakowanie poziome nie jest klasą znak, również w podfolderach A-D.
        if any(re.match(r"^P[-_ ]\d", czesc, re.I) for czesc in plik.relative_to(wzorce).parts):
            continue
        if not (re.match(kod, plik.stem, re.I) or re.fullmatch(kod, plik.parent.name, re.I)):
            continue
        grafika = odczytaj(plik, cv2.IMREAD_UNCHANGED)
        if grafika is not None and grafika.ndim == 3 and grafika.shape[2] in (3, 4):
            grafiki.append(grafika)
    if not grafiki:
        raise ValueError(f"Brak grafik wzorcowych A-D w: {wzorce}")
    return grafiki


def oznakowanie_poziome(obraz, rng):
    # Syntetyczna jezdnia: pasy, linie i strzałki są tłem, bez ramek YOLO.
    h, w = obraz.shape[:2]
    y = int(rng.integers(h // 2, h * 2 // 3))
    szary = cv2.cvtColor(obraz[y:], cv2.COLOR_BGR2GRAY)
    asfalt = cv2.cvtColor(szary // 2 + 25, cv2.COLOR_GRAY2BGR)
    obraz[y:] = asfalt
    kolor = (int(rng.integers(175, 250)),) * 3
    x = int(rng.integers(w // 4, w * 3 // 4))
    typ = int(rng.integers(3))
    if typ == 0:
        for i in range(3):
            a = y + 8 + i * (h - y) // 3
            b = min(h - 1, a + 15 + i * 7)
            cv2.line(obraz, (x, a), (x + i * 8, b), kolor, 3 + i * 2, cv2.LINE_AA)
        cv2.line(obraz, (x - 55, y), (x - 150, h - 1), kolor, 4, cv2.LINE_AA)
    elif typ == 1:
        for i in range(6):
            a = x - 75 + i * 26
            punkty = np.array([(a, y + 10), (a + 11, y + 10),
                               (a + 22, h - 15), (a + 3, h - 15)], dtype=np.int32)
            cv2.fillConvexPoly(obraz, punkty, kolor, cv2.LINE_AA)
    else:
        cv2.arrowedLine(obraz, (x, h - 15), (x + int(rng.integers(-25, 26)), y + 15),
                        kolor, 9, cv2.LINE_AA, tipLength=0.30)


def sztuczne_klatki(folder, liczba, ile_tla, wzorce=WZORCE, road_markings=False):
    grafiki = wczytaj_wzorce(wzorce)
    rng = np.random.default_rng(42)
    rng_tla = np.random.default_rng(43)
    images, labels = folder / "images", folder / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    w, h = 640, 360
    pliki = []
    for i in range(liczba):
        # Losowa faktura tła, bez zdjęć z rzeczywistych nagrań.
        tlo = rng.integers(55, 190, (9, 16, 3), dtype=np.uint8)
        obraz = cv2.resize(tlo, (w, h))
        # Osobny generator zachowuje dotychczasowe losowanie znaków i ramek.
        if road_markings and i % 3 != 0:
            oznakowanie_poziome(obraz, rng_tla)
        wiersze = []
        if i >= ile_tla:
            ile_znakow = int(rng.integers(1, 4))
            razem = rng.random() < 0.5
            x, y = int(rng.integers(30, w - 80)), int(rng.integers(20, h - 190))
            for j in range(ile_znakow):
                znak = grafiki[int(rng.integers(len(grafiki)))]
                zh, zw = znak.shape[:2]
                skala = int(rng.integers(11, 55)) / max(zh, zw)
                sw, sh = max(4, round(zw * skala)), max(4, round(zh * skala))
                znak = cv2.resize(znak, (sw, sh), interpolation=cv2.INTER_AREA)
                if not razem:
                    x = int(rng.integers(10 + j * 200, 145 + j * 200))
                    y = int(rng.integers(20, h - 70))
                fragment = obraz[y:y+sh, x:x+sw]
                if znak.shape[2] == 4:
                    alfa = znak[:, :, 3:4] / 255.0
                    fragment[:] = alfa * znak[:, :, :3] + (1 - alfa) * fragment
                else:
                    fragment[:] = znak
                wiersze.append(f"0 {(x+sw/2)/w:.6f} {(y+sh/2)/h:.6f} {sw/w:.6f} {sh/h:.6f}")
                y += sh + 3
        plik = images / f"{i:04d}.jpg"
        zapisz(plik, obraz)
        (labels / f"{i:04d}.txt").write_text("\n".join(wiersze), encoding="utf-8")
        pliki.append(plik)
    return pliki


def przygotuj(folder, stare_dane=STARE_DANE, wzorce=WZORCE, road_markings=False):
    stare_dane = stare_dane.expanduser().resolve()
    wzorce = wzorce.expanduser().resolve()
    nowe = nowe_klatki("train")
    val = nowe_klatki("val")
    test = stare_klatki("test", stare_dane)
    val_filmy = {identyfikator_filmu(p) for p in val}
    test_filmy = {identyfikator_filmu(p, stary=True) for p in test}
    nowe_filmy = {identyfikator_filmu(p) for p in nowe}
    if nowe_filmy & (val_filmy | test_filmy) or val_filmy & test_filmy:
        raise ValueError("Użyj osobnych filmów do treningu, walidacji i testu.")

    # Jeśli film oznaczono ponownie, wybieramy nowe ramki zamiast starych.
    pomijane = nowe_filmy | val_filmy | test_filmy
    stare = [p for p in stare_klatki("train", stare_dane)
             if identyfikator_filmu(p, stary=True) not in pomijane]
    realne = nowe + stare
    brakujace = []
    for zbior, klatki, katalogi in (
        ("train", realne, (DANE, stare_dane)),
        ("val", val, (DANE,)),
        ("test", test, (stare_dane,)),
    ):
        if not klatki:
            sciezki = ", ".join(f"{k / 'images' / zbior} (etykiety: {k / 'labels' / zbior})"
                                for k in katalogi)
            brakujace.append(f"Brak oznaczonych klatek ({zbior}): {sciezki}")
    if brakujace:
        raise ValueError("\n".join(brakujace))

    ile_tla = sum(not etykieta(p, DANE if p in nowe else stare_dane).stat().st_size for p in realne)
    czyste = sztuczne_klatki(folder / "sztuczne", len(realne), ile_tla, wzorce, road_markings)
    print(f"Trening: {len(realne)} klatek rzeczywistych i {len(czyste)} sztucznych.")
    print(f"Wspólne dane: {len(val)} klatek walidacyjnych i {len(test)} testowych.")
    return (konfiguracja(folder, "realne", realne, val, test),
            konfiguracja(folder, "czyste", czyste, val, test))
