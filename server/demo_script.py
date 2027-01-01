"""Naskah demo: contoh potongan kajian kitab (Arab + terjemahan Indonesia).

Dipakai untuk mode demo (tanpa model) dan untuk pengujian otomatis.
"""

SCRIPT: list[dict] = [
    {
        "ar": "الحمد لله رب العالمين، والصلاة والسلام على أشرف الأنبياء والمرسلين",
        "id": "Segala puji bagi Allah, Tuhan semesta alam, dan salawat serta salam untuk nabi dan rasul yang paling mulia.",
    },
    {
        "ar": "أما بعد، فإن أصدق الحديث كتاب الله، وخير الهدي هدي محمد صلى الله عليه وسلم",
        "id": "Amma ba'du, sesungguhnya sebenar-benar perkataan adalah kitab Allah, dan sebaik-baik petunjuk adalah petunjuk Muhammad ﷺ.",
    },
    {
        "ar": "في مجلسنا هذا سنتحدث عن علم مصطلح الحديث إن شاء الله",
        "id": "Dalam majelis kita ini, kita akan membahas ilmu mustalah hadis, insyaallah.",
    },
    {
        "ar": "الحديث هو ما أضيف إلى النبي صلى الله عليه وسلم من قول أو فعل أو تقرير",
        "id": "Hadis adalah segala yang disandarkan kepada Nabi ﷺ, baik berupa ucapan, perbuatan, maupun ketetapan.",
    },
    {
        "ar": "وأما السند فهو سلسلة الرجال الموصلة إلى المتن",
        "id": "Adapun sanad, ia adalah rangkaian para perawi yang menyampaikan kepada matan.",
    },
    {
        "ar": "والمتن هو كلام النبي صلى الله عليه وسلم الذي ينتهي إليه السند",
        "id": "Sedangkan matan adalah sabda Nabi ﷺ yang menjadi ujung sanad.",
    },
    {
        "ar": "ثم ينقسم الحديث باعتبار قوته إلى صحيح وحسن وضعيف",
        "id": "Kemudian hadis dibagi dari sisi kekuatannya menjadi sahih, hasan, dan daif.",
    },
    {
        "ar": "فالصحيح ما اتصل سنده بنقل العدل الضابط عن مثله من غير شذوذ ولا علة",
        "id": "Hadis sahih ialah yang sanadnya bersambung, diriwayatkan perawi adil dan dabit dari yang semisalnya, tanpa syuzuz dan tanpa illat.",
    },
    {
        "ar": "وهذا العلم شريف، لأن به يعرف المقبول من المردود",
        "id": "Ilmu ini mulia, sebab dengannya diketahui riwayat yang diterima dan yang ditolak.",
    },
    {
        "ar": "فاطلبوا العلم وأخلصوا النية لله عز وجل",
        "id": "Maka tuntutlah ilmu dan ikhlaskan niat untuk Allah 'azza wa jalla.",
    },
    {
        "ar": "بارك الله فيكم، والسلام عليكم ورحمة الله وبركاته",
        "id": "Semoga Allah memberkahi kalian. Wassalamu'alaikum warahmatullahi wabarakatuh.",
    },
]


def partial_indonesian(text_id: str, ratio: float) -> str:
    words = text_id.split()
    if not words:
        return ""
    k = max(1, int(round(len(words) * max(0.0, min(1.0, ratio)))))
    return " ".join(words[:k])
